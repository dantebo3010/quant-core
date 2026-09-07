"""Independent statistical-library oracles for significance functions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.evaluation.significance import (
    benjamini_hochberg,
    deflated_sharpe_ratio,
    newey_west_tstat,
)
from tests.differential._oracles import require


def test_benjamini_hochberg_matches_statsmodels():
    multipletests = require("statsmodels.stats.multitest").multipletests
    p_values = np.array([0.01, 0.04, 0.041, 0.2, 0.9])
    ours = benjamini_hochberg(p_values, alpha=0.1)
    rejected, adjusted, _, _ = multipletests(p_values, alpha=0.1, method="fdr_bh")
    np.testing.assert_array_equal(ours["rejected"], rejected)
    np.testing.assert_allclose(ours["adjusted_p_values"], adjusted, rtol=1e-14)


def test_newey_west_t_stat_matches_statsmodels_without_small_sample_correction():
    sm = require("statsmodels.api")
    cov_hac = require("statsmodels.stats.sandwich_covariance").cov_hac
    values = np.random.default_rng(91).normal(0.03, 0.08, size=100)
    maxlags = 4
    fitted = sm.OLS(values, np.ones((len(values), 1))).fit()
    covariance = cov_hac(fitted, nlags=maxlags, use_correction=False)
    expected_t = float(fitted.params[0] / np.sqrt(covariance[0, 0]))
    actual_t, _ = newey_west_tstat(pd.Series(values), maxlags=maxlags)
    assert actual_t == pytest.approx(expected_t, rel=1e-12)


def test_deflated_sharpe_matches_scipy_moment_formula():
    scipy_stats = require("scipy.stats")
    values = np.random.default_rng(92).standard_t(df=6, size=400) * 0.01 + 0.001
    n_trials = 25
    sample_sr = float(values.mean() / values.std(ddof=1))
    skewness = float(scipy_stats.skew(values, bias=True))
    kurtosis = float(scipy_stats.kurtosis(values, fisher=False, bias=True))
    moment_adjustment = (
        1.0 - skewness * sample_sr + ((kurtosis - 1.0) / 4.0) * sample_sr**2
    )
    sharpe_variance = moment_adjustment / (len(values) - 1)
    euler_gamma = np.euler_gamma
    expected_max = np.sqrt(sharpe_variance) * (
        (1.0 - euler_gamma) * scipy_stats.norm.ppf(1.0 - 1.0 / n_trials)
        + euler_gamma * scipy_stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    )
    expected_z = (
        (sample_sr - expected_max)
        * np.sqrt(len(values) - 1)
        / np.sqrt(moment_adjustment)
    )
    expected_probability = scipy_stats.norm.cdf(expected_z)

    actual_z, actual_probability = deflated_sharpe_ratio(values, n_trials=n_trials)
    assert actual_z == pytest.approx(expected_z, rel=1e-9)
    assert actual_probability == pytest.approx(expected_probability, rel=1e-9)
