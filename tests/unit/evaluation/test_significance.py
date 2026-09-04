from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.evaluation.significance import (
    benjamini_hochberg,
    deflated_sharpe_ratio,
    ic_significance,
    newey_west_tstat,
    probability_of_backtest_overfitting,
)


def test_ic_significance_short_series_returns_default():
    assert ic_significance(pd.Series([0.1])) == (0.0, 1.0)


def test_ic_significance_strongly_positive_is_significant(rng):
    ic_series = pd.Series(rng.normal(0.1, 0.02, size=100))
    t_stat, p_value = ic_significance(ic_series)
    assert t_stat > 0
    assert p_value < 0.01


def test_ic_significance_zero_mean_is_not_significant(rng):
    ic_series = pd.Series(rng.normal(0.0, 0.1, size=200))
    _t_stat, p_value = ic_significance(ic_series)
    assert p_value > 0.05  # not guaranteed but overwhelmingly likely at this n/effect size


def test_newey_west_matches_plain_ttest_when_no_autocorrelation(rng):
    ic_series = pd.Series(rng.normal(0.05, 0.1, size=300))
    t_plain, _p_plain = ic_significance(ic_series)
    t_nw, _p_nw = newey_west_tstat(ic_series)
    # HAC correction should be close to the plain test absent autocorrelation
    assert t_nw == pytest.approx(t_plain, rel=0.3)


def test_newey_west_short_series_returns_default():
    assert newey_west_tstat(pd.Series([0.1])) == (0.0, 1.0)


def test_deflated_sharpe_short_series_is_zero():
    assert deflated_sharpe_ratio(np.array([0.1, 0.2]), n_trials=1) == (0.0, 1.0)


def test_deflated_sharpe_more_trials_deflates_significance(rng):
    values = rng.normal(0.001, 0.01, size=200)
    z_1, _ = deflated_sharpe_ratio(values, n_trials=1)
    z_many, _ = deflated_sharpe_ratio(values, n_trials=1000)
    assert z_many < z_1


def test_pbo_insufficient_data_returns_uninformative():
    ic_series = pd.Series(np.random.default_rng(1).normal(size=10))
    result = probability_of_backtest_overfitting(ic_series, rng=np.random.default_rng(1))
    assert result["pbo"] == 0.5
    assert "error" in result


def test_pbo_bounded_0_1(rng):
    ic_series = pd.Series(rng.normal(0.02, 0.05, size=100))
    result = probability_of_backtest_overfitting(ic_series, n_bootstrap=200, rng=rng)
    assert 0.0 <= result["pbo"] <= 1.0
    assert result["n_is_periods"] + result["n_oos_periods"] == 100


def test_pbo_requires_rng():
    ic_series = pd.Series(np.random.default_rng(1).normal(size=50))
    with pytest.raises(TypeError):
        probability_of_backtest_overfitting(ic_series)


def test_benjamini_hochberg_all_significant():
    result = benjamini_hochberg(np.array([0.001, 0.002, 0.003]), alpha=0.1)
    assert result["n_significant"] == 3
    assert result["rejected"].all()


def test_benjamini_hochberg_none_significant():
    result = benjamini_hochberg(np.array([0.5, 0.6, 0.9]), alpha=0.1)
    assert result["n_significant"] == 0


def test_benjamini_hochberg_empty_input():
    result = benjamini_hochberg(np.array([]))
    assert result["n_significant"] == 0


def test_benjamini_hochberg_adjusted_p_value_formula():
    """adjusted_p_values matches the source's elementwise formula
    p_(i) * n / i (not the textbook running-minimum variant, which would
    additionally guarantee monotonicity in sorted order) -- see the
    "Notes" section of benjamini_hochberg's docstring for why."""
    p = np.array([0.5, 0.01, 0.3, 0.02, 0.9])
    result = benjamini_hochberg(p, alpha=0.1)
    n = len(p)
    order = np.argsort(p)
    for rank, orig_idx in enumerate(order):
        expected = min(1.0, p[orig_idx] * n / (rank + 1))
        assert result["adjusted_p_values"][orig_idx] == pytest.approx(expected)
