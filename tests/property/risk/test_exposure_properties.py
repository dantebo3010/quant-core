"""Property tests for quant_core.risk.exposure."""

from __future__ import annotations

import numpy as np
import pytest

from quant_core.risk.exposure import (
    factor_exposure,
    historical_cvar,
    historical_var,
    scenario_returns,
    stress_pnl,
    tracking_error,
)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_historical_cvar_never_less_than_var(seed):
    rng = np.random.default_rng(seed)
    returns = rng.standard_t(df=4, size=300) * 0.02
    for level in (0.9, 0.95, 0.99):
        var = historical_var(returns, level=level)
        cvar = historical_cvar(returns, level=level)
        assert cvar >= var - 1e-9


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_historical_var_monotonic_in_level(seed):
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0, 0.02, size=500)
    var_90 = historical_var(returns, level=0.90)
    var_95 = historical_var(returns, level=0.95)
    var_99 = historical_var(returns, level=0.99)
    assert var_90 <= var_95 <= var_99


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_tracking_error_nonnegative_and_symmetric_in_swap(seed):
    rng = np.random.default_rng(seed)
    k = 4
    a = rng.normal(size=(k, k * 4))
    sigma = np.cov(a)
    w = rng.dirichlet(np.ones(k))
    b = rng.dirichlet(np.ones(k))
    te = tracking_error(w, b, sigma)
    assert te >= 0
    assert te == pytest.approx(tracking_error(b, w, sigma))


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_stress_pnl_linear_in_shocks(seed):
    rng = np.random.default_rng(seed)
    positions = rng.normal(size=5)
    shocks_a = rng.normal(size=5)
    shocks_b = rng.normal(size=5)
    combined = stress_pnl(positions, shocks_a + shocks_b)
    separate = stress_pnl(positions, shocks_a) + stress_pnl(positions, shocks_b)
    assert combined == pytest.approx(separate)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_factor_exposure_zero_weights_is_zero(seed):
    rng = np.random.default_rng(seed)
    exposures = rng.normal(size=(6, 3))
    result = factor_exposure(np.zeros(6), exposures)
    np.testing.assert_allclose(result, np.zeros(3))


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_scenario_returns_then_stress_pnl_matches_direct_factor_projection(seed):
    rng = np.random.default_rng(seed)
    n_assets, n_factors = 5, 2
    exposures = rng.normal(size=(n_assets, n_factors))
    positions = rng.normal(size=n_assets)
    factor_shocks = rng.normal(size=n_factors)

    asset_shocks = scenario_returns(exposures, factor_shocks)
    pnl_via_projection = stress_pnl(positions, asset_shocks)

    # Equivalent to projecting positions into factor space first, then
    # applying the factor shock directly (linearity of the factor model).
    factor_positions = exposures.T @ positions
    pnl_via_factor_space = float(factor_shocks @ factor_positions)

    assert pnl_via_projection == pytest.approx(pnl_via_factor_space)
