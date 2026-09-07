"""Differential tests against the analysis_v2 sources for Batch 4."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.evaluation.resampling import block_bootstrap_ic_test
from quant_core.evaluation.significance import (
    ic_significance,
    legacy_benjamini_hochberg,
    legacy_deflated_sharpe_significance,
    legacy_newey_west_tstat,
)
from tests.differential._oracles import require_analysis_v2_module


@pytest.fixture
def ic_core():
    return require_analysis_v2_module("analysis_v2/core/ic_core.py")


@pytest.fixture
def bootstrap_mod():
    return require_analysis_v2_module("analysis_v2/evaluation/robustness/bootstrap.py")


@pytest.fixture
def dsr_mod():
    return require_analysis_v2_module("analysis_v2/evaluation/statistics/significance/dsr.py")


def test_ic_significance_matches_legacy(ic_core, rng):
    ic_series = pd.Series(rng.normal(0.05, 0.1, size=80))
    ours = ic_significance(ic_series)
    theirs = ic_core.ic_significance(ic_series, return_t_stat=True)
    np.testing.assert_allclose(ours, theirs, rtol=1e-6)


def test_newey_west_matches_legacy(ic_core, rng):
    ic_series = pd.Series(rng.normal(0.03, 0.08, size=150))
    ours = legacy_newey_west_tstat(ic_series)
    theirs = ic_core.ic_newey_west_tstat(ic_series)
    np.testing.assert_allclose(ours, theirs, rtol=1e-6)


def test_benjamini_hochberg_rejected_matches_legacy(bootstrap_mod, rng):
    p_values = rng.uniform(0, 1, size=30).tolist()
    ours = legacy_benjamini_hochberg(np.array(p_values), alpha=0.1)
    theirs = bootstrap_mod.benjamini_hochberg_correction(p_values, alpha=0.1)
    np.testing.assert_array_equal(ours["rejected"], theirs["rejected"])
    np.testing.assert_allclose(ours["adjusted_p_values"], theirs["adjusted_p_values"], rtol=1e-8)


def test_deflated_sharpe_single_trial_matches_legacy(dsr_mod, rng):
    values = rng.normal(0.02, 0.05, size=100)
    ours = legacy_deflated_sharpe_significance(values, n_trials=1)
    theirs = dsr_mod.compute_dsr(values, n_trials=1)
    np.testing.assert_allclose(ours, theirs, rtol=1e-6)


def test_deflated_sharpe_multi_trial_matches_legacy(dsr_mod, rng):
    values = rng.normal(0.02, 0.05, size=100)
    ours = legacy_deflated_sharpe_significance(values, n_trials=50)
    theirs = dsr_mod.compute_dsr(values, n_trials=50)
    np.testing.assert_allclose(ours, theirs, rtol=1e-5)


def test_block_bootstrap_ic_test_parametric_part_matches_both_legacy_copies(
    ic_core, bootstrap_mod, rng
):
    """Both legacy files had the *same* t-stat/p-value formula (only the
    bootstrap draws differ by RNG); verify the parametric half against
    both to confirm they really are duplicates, not divergent."""
    ic_series = pd.Series(rng.normal(0.05, 0.1, size=60))
    ours = block_bootstrap_ic_test(ic_series, n_bootstrap=10, rng=np.random.default_rng(1))
    theirs_a = ic_core.block_bootstrap_ic_test(ic_series, n_bootstrap=10, random_state=1)
    theirs_b = bootstrap_mod.block_bootstrap_ic_test(ic_series, n_bootstrap=10, random_state=1)
    assert ours["mean_ic"] == pytest.approx(theirs_a["mean_ic"])
    assert ours["t_stat"] == pytest.approx(theirs_a["t_stat"])
    assert ours["p_value"] == pytest.approx(theirs_a["p_value"], rel=1e-6)
    assert theirs_a["t_stat"] == pytest.approx(theirs_b["t_stat"])
    assert theirs_a["p_value"] == pytest.approx(theirs_b["p_value"])
