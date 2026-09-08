"""Property tests for quant_core.risk.covariance."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.risk.covariance import (
    effective_sample_size,
    ewma_covariance,
    ledoit_wolf_shrinkage,
    newey_west_adjust,
    project_psd,
)


def _factor_returns(seed, n=100, k=4):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    cols = [f"f{i}" for i in range(k)]
    return pd.DataFrame(rng.normal(0.0, 0.01, size=(n, k)), index=dates, columns=cols)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_ewma_covariance_always_psd(seed):
    fr = _factor_returns(seed, k=int(np.random.default_rng(seed).integers(2, 6)))
    cov = ewma_covariance(fr)
    eigvals = np.linalg.eigvalsh(cov.to_numpy())
    assert (eigvals > -1e-9).all()


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_ewma_covariance_diagonal_nonnegative(seed):
    fr = _factor_returns(seed)
    cov = ewma_covariance(fr)
    assert (np.diag(cov.to_numpy()) >= 0).all()


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_newey_west_adjust_always_psd(seed):
    fr = _factor_returns(seed, n=150)
    cov = ewma_covariance(fr)
    adjusted = newey_west_adjust(fr, cov)
    eigvals = np.linalg.eigvalsh(adjusted.to_numpy())
    assert (eigvals > -1e-7).all()


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_ledoit_wolf_shrinkage_bounded(seed):
    rng = np.random.default_rng(seed)
    returns = pd.DataFrame(rng.normal(0.0, 0.01, size=(40, 6)))
    _shrunk, shrinkage = ledoit_wolf_shrinkage(returns)
    assert 0.0 <= shrinkage <= 1.0


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_effective_sample_size_between_2_and_n(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(10, 500))
    halflife = float(rng.uniform(1.0, 300.0))
    ess = effective_sample_size(n, halflife=halflife)
    assert 2 <= ess <= n


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_project_psd_output_always_psd_and_symmetric(seed):
    rng = np.random.default_rng(seed)
    k = int(rng.integers(2, 8))
    a = rng.normal(0.0, 1.0, size=(k, k))  # arbitrary, not symmetric, not PSD
    out = project_psd(a)
    np.testing.assert_allclose(out, out.T, atol=1e-10)
    eigvals = np.linalg.eigvalsh(out)
    assert (eigvals >= 1e-12 - 1e-10).all()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_project_psd_is_idempotent(seed):
    rng = np.random.default_rng(seed)
    k = int(rng.integers(2, 6))
    a = rng.normal(0.0, 1.0, size=(k, k))
    once = project_psd(a)
    twice = project_psd(once)
    np.testing.assert_allclose(once, twice, atol=1e-9)
