"""Differential tests against analysis_v2/factors/risk_model/covariance.py
and analysis_v2/backtesting/optimization.py::ledoit_wolf_shrinkage -- the
B6 covariance oracle sources. See docs/migration/inventory.md section 3,
B6.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.risk.covariance import (
    constant_correlation_shrinkage,
    effective_sample_size,
    eigenfactor_adjust,
    estimate_factor_cov,
    ewma_covariance,
    newey_west_adjust,
)
from tests.differential._oracles import require_analysis_v2_module


@pytest.fixture
def risk_model_cov():
    return require_analysis_v2_module("analysis_v2/factors/risk_model/covariance.py")


@pytest.fixture
def optimization():
    return require_analysis_v2_module("analysis_v2/backtesting/optimization.py")


def _factor_returns(seed, n=100, k=4):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    cols = [f"f{i}" for i in range(k)]
    return pd.DataFrame(rng.normal(0.0, 0.01, size=(n, k)), index=dates, columns=cols)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_ewma_covariance_matches_source(risk_model_cov, seed):
    fr = _factor_returns(seed)
    got = ewma_covariance(fr)
    want = risk_model_cov.ewma_covariance(fr)
    np.testing.assert_allclose(got.to_numpy(), want.to_numpy())


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_newey_west_adjust_matches_source(risk_model_cov, seed):
    fr = _factor_returns(seed, n=150)
    cov = ewma_covariance(fr)
    got = newey_west_adjust(fr, cov)
    want = risk_model_cov.newey_west_adjust(fr, cov)
    np.testing.assert_allclose(got.to_numpy(), want.to_numpy(), atol=1e-10)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_eigenfactor_adjust_matches_source_with_same_seed(risk_model_cov, seed):
    fr = _factor_returns(seed, n=100, k=3)
    cov = ewma_covariance(fr)
    got = eigenfactor_adjust(cov, n_periods=50, rng=np.random.default_rng(99), n_simulations=20)
    want = risk_model_cov.eigenfactor_adjust(cov, n_periods=50, n_simulations=20, seed=99)
    np.testing.assert_allclose(got.to_numpy(), want.to_numpy())


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_effective_sample_size_matches_source(risk_model_cov, seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(10, 300))
    halflife = float(rng.uniform(1.0, 200.0))
    got = effective_sample_size(n, halflife=halflife)
    want = risk_model_cov.effective_sample_size(n, halflife)
    assert got == want


@pytest.mark.parametrize("seed", [1, 2])
def test_estimate_factor_cov_matches_source_with_same_seed(risk_model_cov, seed):
    fr = _factor_returns(seed, n=100, k=3)
    got = estimate_factor_cov(fr, rng=np.random.default_rng(11), eigenfactor_simulations=15)
    want = risk_model_cov.estimate_factor_cov(fr, eigenfactor_simulations=15, seed=11)
    np.testing.assert_allclose(got.to_numpy(), want.to_numpy())


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_constant_correlation_shrinkage_matches_source(optimization, seed):
    rng = np.random.default_rng(seed)
    returns = pd.DataFrame(rng.normal(0.0, 0.01, size=(40, 6)))
    got_cov, got_shrinkage = constant_correlation_shrinkage(returns)
    want_cov, want_shrinkage = optimization.ledoit_wolf_shrinkage(returns)
    np.testing.assert_allclose(got_cov, want_cov)
    assert got_shrinkage == pytest.approx(want_shrinkage)
