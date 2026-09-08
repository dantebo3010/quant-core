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


def test_historical_var_hand_computed():
    # 20 values, 5th percentile (level=0.95) is the 2nd-smallest ~= -0.19.
    returns = np.array([i / 100.0 for i in range(-20, 0)] + [i / 100.0 for i in range(1, 21)])
    var = historical_var(returns, level=0.95)
    expected = -np.percentile(returns, 5.0)
    assert var == pytest.approx(expected)


def test_historical_var_all_gains_can_be_negative():
    returns = np.array([0.01, 0.02, 0.03, 0.04, 0.05])
    var = historical_var(returns, level=0.5)
    assert var < 0  # median gain -> "VaR" says no loss expected


def test_historical_var_rejects_bad_level():
    with pytest.raises(ValueError):
        historical_var(np.array([0.01]), level=0.0)
    with pytest.raises(ValueError):
        historical_var(np.array([0.01]), level=1.0)


def test_historical_var_empty_is_nan():
    assert np.isnan(historical_var(np.array([])))


def test_historical_var_drops_nan():
    returns = np.array([0.01, np.nan, -0.02, -0.03, 0.02])
    var_with_nan = historical_var(returns, level=0.8)
    var_without = historical_var(np.array([0.01, -0.02, -0.03, 0.02]), level=0.8)
    assert var_with_nan == pytest.approx(var_without)


def test_historical_cvar_hand_computed():
    returns = np.array([-0.10, -0.05, -0.01, 0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    threshold = np.percentile(returns, 20.0)  # level=0.8
    tail = returns[returns <= threshold]
    expected = -tail.mean()
    assert historical_cvar(returns, level=0.8) == pytest.approx(expected)


def test_historical_cvar_at_least_as_large_as_var():
    rng = np.random.default_rng(0)
    returns = rng.normal(0.0, 0.02, size=500)
    var = historical_var(returns, level=0.95)
    cvar = historical_cvar(returns, level=0.95)
    assert cvar >= var - 1e-12


def test_historical_cvar_empty_is_nan():
    assert np.isnan(historical_cvar(np.array([])))


def test_factor_exposure_hand_computed():
    weights = np.array([0.5, 0.3, 0.2])
    exposures = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    result = factor_exposure(weights, exposures)
    np.testing.assert_allclose(result, [0.5 * 1 + 0.2 * 1, 0.3 * 1 + 0.2 * 1])


def test_factor_exposure_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        factor_exposure(np.array([0.5, 0.5]), np.ones((3, 2)))


def test_tracking_error_zero_when_weights_equal_benchmark():
    sigma = np.array([[1.0, 0.2], [0.2, 2.0]])
    w = np.array([0.6, 0.4])
    assert tracking_error(w, w, sigma) == pytest.approx(0.0)


def test_tracking_error_hand_computed():
    sigma = np.eye(2)
    w = np.array([0.7, 0.3])
    b = np.array([0.5, 0.5])
    active = w - b
    expected = float(np.sqrt(active @ sigma @ active))
    assert tracking_error(w, b, sigma) == pytest.approx(expected)


def test_stress_pnl_single_scenario():
    positions = np.array([100.0, -50.0, 20.0])
    shocks = np.array([-0.1, 0.2, 0.05])
    result = stress_pnl(positions, shocks)
    assert isinstance(result, float)
    assert result == pytest.approx(100 * -0.1 + -50 * 0.2 + 20 * 0.05)


def test_stress_pnl_multiple_scenarios():
    positions = np.array([100.0, -50.0])
    shocks = np.array([[-0.1, 0.2], [0.05, -0.05]])
    result = stress_pnl(positions, shocks)
    expected = shocks @ positions
    np.testing.assert_allclose(result, expected)


def test_stress_pnl_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        stress_pnl(np.array([1.0, 2.0]), np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError):
        stress_pnl(np.array([1.0, 2.0]), np.ones((2, 3)))
    with pytest.raises(ValueError):
        stress_pnl(np.array([1.0, 2.0]), np.ones((2, 2, 2)))


def test_scenario_returns_single_scenario_matches_stress_pnl():
    exposures = np.array([[1.0, 0.5], [0.0, 1.0], [2.0, 0.0]])
    factor_shocks = np.array([0.01, -0.02])
    asset_returns = scenario_returns(exposures, factor_shocks)
    np.testing.assert_allclose(asset_returns, exposures @ factor_shocks)

    positions = np.array([10.0, -5.0, 3.0])
    pnl = stress_pnl(positions, asset_returns)
    assert pnl == pytest.approx(asset_returns @ positions)


def test_scenario_returns_multiple_scenarios():
    exposures = np.array([[1.0, 0.5], [0.0, 1.0]])
    factor_shocks = np.array([[0.01, -0.02], [0.03, 0.0]])
    result = scenario_returns(exposures, factor_shocks)
    expected = factor_shocks @ exposures.T
    np.testing.assert_allclose(result, expected)
    assert result.shape == (2, 2)


def test_scenario_returns_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        scenario_returns(np.ones((3, 2)), np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError):
        scenario_returns(np.ones(3), np.array([1.0]))
