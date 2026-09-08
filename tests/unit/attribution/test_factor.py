from __future__ import annotations

import numpy as np
import pytest

from quant_core.attribution.factor import factor_return_attribution


def test_factor_return_attribution_noiseless_single_factor_recovers_exact_params():
    x = np.array([0.01, 0.02, -0.01, 0.005, 0.0, 0.015, -0.005, 0.02, 0.01, -0.02])
    alpha_daily = 0.001
    beta = 2.0
    y = alpha_daily + beta * x
    result = factor_return_attribution(y, x, periods_per_year=252.0)
    assert result.alpha_annualized == pytest.approx(alpha_daily * 252.0, abs=1e-8)
    np.testing.assert_allclose(result.factor_loadings, [beta], atol=1e-8)
    assert result.r_squared == pytest.approx(1.0, abs=1e-8)
    assert result.residual_volatility == pytest.approx(0.0, abs=1e-6)


def test_factor_return_attribution_multi_factor_noiseless():
    rng = np.random.default_rng(2)
    n = 30
    x = rng.normal(0.0, 0.01, size=(n, 2))
    betas = np.array([1.5, -0.5])
    y = 0.0002 + x @ betas
    result = factor_return_attribution(y, x, periods_per_year=252.0)
    np.testing.assert_allclose(result.factor_loadings, betas, atol=1e-8)
    assert result.r_squared == pytest.approx(1.0, abs=1e-8)


def test_factor_return_attribution_contributions_hand_computed():
    x = np.array([0.01, 0.02, -0.01, 0.005, 0.0, 0.015, -0.005, 0.02, 0.01, -0.02])
    y = 0.0 + 3.0 * x
    result = factor_return_attribution(y, x, periods_per_year=252.0)
    expected_contribution = 3.0 * x.mean() * 252.0
    assert result.factor_contributions[0] == pytest.approx(expected_contribution, abs=1e-8)


def test_factor_return_attribution_zero_r_squared_when_uncorrelated_but_constant_target():
    x = np.array([0.01, -0.01, 0.02, -0.02, 0.005, -0.005])
    y = np.full(6, 0.001)  # constant target: ss_tot == 0
    result = factor_return_attribution(y, x, periods_per_year=252.0)
    assert result.r_squared == pytest.approx(0.0)


def test_factor_return_attribution_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        factor_return_attribution(np.zeros(5), np.zeros((4, 1)), periods_per_year=252.0)


def test_factor_return_attribution_rejects_too_few_observations():
    with pytest.raises(ValueError):
        factor_return_attribution(np.zeros(2), np.zeros((2, 1)), periods_per_year=252.0)


def test_factor_return_attribution_accepts_1d_factor_returns():
    x = np.array([0.01, 0.02, -0.01, 0.005, 0.0, 0.015, -0.005, 0.02])
    y = 0.0 + 1.0 * x
    result = factor_return_attribution(y, x, periods_per_year=252.0)
    assert len(result.factor_loadings) == 1
