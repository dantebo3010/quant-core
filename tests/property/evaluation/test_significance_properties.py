"""Property tests for quant_core.evaluation.significance and .resampling."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.evaluation.resampling import block_bootstrap_ic_test
from quant_core.evaluation.significance import (
    benjamini_hochberg,
    deflated_sharpe_ratio,
    ic_significance,
    probability_of_backtest_overfitting,
)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_ic_significance_p_value_bounded_0_1(seed):
    rng = np.random.default_rng(seed)
    ic_series = pd.Series(rng.normal(size=100))
    _, p = ic_significance(ic_series)
    assert 0.0 <= p <= 1.0


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_pbo_bounded_0_1_property(seed):
    rng = np.random.default_rng(seed)
    ic_series = pd.Series(rng.normal(0.0, 0.05, size=80))
    result = probability_of_backtest_overfitting(ic_series, n_bootstrap=100, rng=rng)
    assert 0.0 <= result["pbo"] <= 1.0


def test_benjamini_hochberg_rejected_subset_of_below_alpha():
    """Only p-values that individually pass the BH threshold ladder can be
    rejected; nothing above alpha itself can ever be rejected."""
    rng = np.random.default_rng(7)
    p = rng.uniform(0, 1, size=50)
    result = benjamini_hochberg(p, alpha=0.1)
    # every rejected p-value must be <= alpha (necessary, not sufficient)
    assert (p[result["rejected"]] <= 0.1).all()


def test_benjamini_hochberg_more_conservative_alpha_rejects_no_more():
    rng = np.random.default_rng(8)
    p = rng.uniform(0, 1, size=50)
    loose = benjamini_hochberg(p, alpha=0.2)
    tight = benjamini_hochberg(p, alpha=0.05)
    assert tight["n_significant"] <= loose["n_significant"]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_block_bootstrap_p_value_bounded_0_1(seed):
    rng = np.random.default_rng(seed)
    ic_series = pd.Series(rng.normal(0.02, 0.05, size=60))
    result = block_bootstrap_ic_test(ic_series, n_bootstrap=100, rng=rng)
    assert 0.0 <= result["bootstrap_p_value"] <= 1.0


def test_dsr_more_trials_never_increases_z_score():
    rng = np.random.default_rng(9)
    values = rng.normal(0.01, 0.02, size=150)
    trials = [1, 2, 5, 10, 50, 200]
    zs = [deflated_sharpe_ratio(values, n_trials=t)[0] for t in trials]
    assert all(zs[i] >= zs[i + 1] - 1e-9 for i in range(len(zs) - 1))
