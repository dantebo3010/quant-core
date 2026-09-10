"""Golden anchors for quant_core.evaluation.significance / .resampling /
._stats."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core.evaluation._stats import normal_cdf, normal_ppf, t_cdf
from quant_core.evaluation.resampling import (
    block_bootstrap_ic_test,
    block_bootstrap_mean,
    permutation_test_mean,
)
from quant_core.evaluation.significance import (
    benjamini_hochberg,
    deflated_sharpe_ratio,
    ic_significance,
    legacy_benjamini_hochberg,
    legacy_deflated_sharpe_significance,
    legacy_newey_west_tstat,
    newey_west_tstat,
    probability_of_backtest_overfitting,
    split_bootstrap_overfit_probability,
)
from tests.golden._harness import assert_golden

RTOL = 1e-9
ATOL = 1e-12


def test_golden_normal_cdf_ppf():
    xs = [-2.0, -1.0, 0.0, 1.0, 2.0]
    assert_golden(
        "evaluation.normal_cdf", {"xs": xs}, [normal_cdf(x) for x in xs], rtol=RTOL, atol=ATOL
    )
    ps = [0.05, 0.25, 0.5, 0.75, 0.95]
    assert_golden(
        "evaluation.normal_ppf", {"ps": ps}, [normal_ppf(p) for p in ps], rtol=1e-8, atol=ATOL
    )


def test_golden_t_cdf():
    xs = [-2.0, -1.0, 0.0, 1.0, 2.0]
    assert_golden(
        "evaluation.t_cdf_df10", {"xs": xs}, [t_cdf(x, df=10) for x in xs], rtol=RTOL, atol=ATOL
    )


def test_golden_ic_significance():
    ic_series = pd.Series(np.random.default_rng(501).normal(0.05, 0.1, size=60))
    assert_golden(
        "evaluation.ic_significance",
        {"seed": 501},
        list(ic_significance(ic_series)),
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_newey_west():
    ic_series = pd.Series(np.random.default_rng(502).normal(0.03, 0.08, size=80))
    assert_golden(
        "evaluation.newey_west",
        {"seed": 502},
        list(newey_west_tstat(ic_series)),
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_deflated_sharpe():
    values = np.random.default_rng(503).normal(0.02, 0.05, size=100)
    assert_golden(
        "evaluation.dsr",
        {"seed": 503},
        list(deflated_sharpe_ratio(values, n_trials=20)),
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_pbo():
    performance = pd.DataFrame(np.random.default_rng(504).normal(0.02, 0.05, size=(80, 6)))
    result = probability_of_backtest_overfitting(performance, n_partitions=8)
    assert_golden("evaluation.pbo", {"seed": 504}, result["pbo"], rtol=1e-6, atol=1e-6)


def test_golden_benjamini_hochberg():
    p = np.random.default_rng(505).uniform(0, 1, size=20)
    result = benjamini_hochberg(p, alpha=0.1)
    assert_golden(
        "evaluation.bh_adjusted",
        {"seed": 505},
        result["adjusted_p_values"].tolist(),
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_block_bootstrap_ic_test():
    ic_series = pd.Series(np.random.default_rng(506).normal(0.03, 0.1, size=60))
    result = block_bootstrap_ic_test(ic_series, n_bootstrap=100, rng=np.random.default_rng(1))
    assert_golden(
        "evaluation.block_bootstrap_p",
        {"seed": 506},
        result["bootstrap_p_value"],
        rtol=1e-6,
        atol=1e-6,
    )


# Every function below draws from an explicitly-seeded Generator, so the
# frozen value is reproducible: an anchor over a resampling routine is only
# meaningful because the randomness is a parameter, never a hidden clock or
# global seed (AGENTS.md's "no hidden random seed").
def _sample_values():
    return np.random.default_rng(506).normal(0.001, 0.02, 200)


def test_golden_block_bootstrap_mean():
    draws = block_bootstrap_mean(
        _sample_values(), block_size=10, n_bootstrap=200, rng=np.random.default_rng(11)
    )
    assert_golden(
        "evaluation.block_bootstrap_mean",
        {"seed": 506, "rng": 11},
        [float(np.mean(draws)), float(np.std(draws, ddof=1)), float(np.quantile(draws, 0.05))],
        rtol=1e-9,
        atol=1e-12,
    )


def test_golden_permutation_test_mean():
    result = permutation_test_mean(
        _sample_values(), n_permutations=200, rng=np.random.default_rng(12)
    )
    assert_golden(
        "evaluation.permutation_test_mean",
        {"seed": 506, "rng": 12},
        [result["observed_mean"], result["p_value"]],
        rtol=1e-9,
        atol=1e-12,
    )


def test_golden_split_bootstrap_overfit_probability():
    ic_series = pd.Series(_sample_values())
    result = split_bootstrap_overfit_probability(
        ic_series, oos_ratio=0.3, n_bootstrap=200, rng=np.random.default_rng(13)
    )
    assert_golden(
        "evaluation.split_bootstrap_overfit",
        {"seed": 506, "rng": 13},
        [result["probability"], result["real_is_value"], result["real_oos_value"]],
        rtol=1e-9,
        atol=1e-12,
    )


def test_golden_legacy_newey_west_tstat():
    ic_series = pd.Series(_sample_values())
    tstat, p_value = legacy_newey_west_tstat(ic_series, maxlags=5)
    assert_golden(
        "evaluation.legacy_newey_west", {"seed": 506}, [tstat, p_value], rtol=RTOL, atol=ATOL
    )


def test_golden_legacy_deflated_sharpe_significance():
    sharpe, p_value = legacy_deflated_sharpe_significance(_sample_values(), n_trials=10)
    assert_golden(
        "evaluation.legacy_dsr",
        {"seed": 506, "n_trials": 10},
        [sharpe, p_value],
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_legacy_benjamini_hochberg():
    p_values = np.array([0.001, 0.008, 0.02, 0.04, 0.2, 0.5, 0.9])
    result = legacy_benjamini_hochberg(p_values, alpha=0.1)
    assert_golden(
        "evaluation.legacy_bh_adjusted",
        {"p_values": list(p_values), "alpha": 0.1},
        list(result["adjusted_p_values"]),
        rtol=RTOL,
        atol=ATOL,
    )
