from __future__ import annotations

import sys

import numpy as np
import pytest

from quant_core.exceptions import InfeasibleError, NumericalError
from quant_core.portfolio.optimization import (
    mean_variance_weights,
    minimum_variance_weights,
    risk_budget_weights,
)
from quant_core.portfolio.weights import inverse_volatility_weights

cvxpy = pytest.importorskip("cvxpy")


def test_minimum_variance_weights_diagonal_covariance_matches_inverse_variance():
    # For a diagonal covariance, the analytic minimum-variance solution is
    # inverse-variance weighting (a textbook special case, not
    # inverse-volatility -- squared, not linear).
    variances = np.array([1.0, 4.0, 9.0])
    sigma = np.diag(variances)
    result = minimum_variance_weights(sigma)
    inv_var = 1.0 / variances
    expected = inv_var / inv_var.sum()
    np.testing.assert_allclose(result.weights, expected, atol=1e-6)
    assert result.converged
    assert result.weights.sum() == pytest.approx(1.0, abs=1e-6)


def test_minimum_variance_weights_equal_variance_diagonal_is_equal_weight():
    sigma = np.eye(4)
    result = minimum_variance_weights(sigma)
    np.testing.assert_allclose(result.weights, np.full(4, 0.25), atol=1e-6)


def test_minimum_variance_weights_respects_weight_bounds():
    sigma = np.array([[1.0, 0.0], [0.0, 100.0]])
    result = minimum_variance_weights(sigma, weight_bounds=(0.3, 0.7))
    assert result.weights[0] == pytest.approx(0.7, abs=1e-4)
    assert result.weights[1] == pytest.approx(0.3, abs=1e-4)


def test_minimum_variance_weights_infeasible_bounds_raises():
    sigma = np.eye(3)
    with pytest.raises(InfeasibleError):
        minimum_variance_weights(sigma, weight_bounds=(0.5, 0.6))


def test_minimum_variance_weights_rejects_non_square_covariance():
    with pytest.raises(ValueError):
        minimum_variance_weights(np.ones((2, 3)))


def test_minimum_variance_weights_raises_numerical_error_without_solver_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "cvxpy", None)
    with pytest.raises(NumericalError, match="solver"):
        minimum_variance_weights(np.eye(2))


def test_mean_variance_weights_zero_expected_returns_matches_minimum_variance():
    sigma = np.array([[1.0, 0.2], [0.2, 2.0]])
    mv = minimum_variance_weights(sigma)
    mvo = mean_variance_weights(np.zeros(2), sigma, risk_aversion=3.0)
    np.testing.assert_allclose(mvo.weights, mv.weights, atol=1e-5)


def test_mean_variance_weights_prefers_higher_expected_return_asset():
    sigma = np.eye(2)
    result = mean_variance_weights(np.array([0.0, 0.1]), sigma, risk_aversion=1.0)
    assert result.weights[1] > result.weights[0]


def test_mean_variance_weights_higher_risk_aversion_moves_toward_minimum_variance():
    sigma = np.array([[1.0, 0.0], [0.0, 4.0]])
    mu = np.array([0.05, 0.2])
    low_aversion = mean_variance_weights(mu, sigma, risk_aversion=0.01)
    high_aversion = mean_variance_weights(mu, sigma, risk_aversion=1000.0)
    mv = minimum_variance_weights(sigma)
    assert abs(high_aversion.weights[0] - mv.weights[0]) < abs(
        low_aversion.weights[0] - mv.weights[0]
    )


def test_mean_variance_weights_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        mean_variance_weights(np.zeros(3), np.eye(2), risk_aversion=1.0)


def test_mean_variance_weights_risk_aversion_has_no_default():
    with pytest.raises(TypeError):
        mean_variance_weights(np.zeros(2), np.eye(2))  # type: ignore[call-arg]


def test_mean_variance_weights_raises_numerical_error_without_solver_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "cvxpy", None)
    with pytest.raises(NumericalError, match="solver"):
        mean_variance_weights(np.zeros(2), np.eye(2), risk_aversion=1.0)


def test_risk_budget_weights_equal_budget_on_diagonal_covariance_matches_inverse_volatility():
    # Equal risk contribution with a diagonal covariance is the textbook
    # inverse-volatility portfolio: each asset's contribution is
    # w_i * sigma_i^2, equalizing that requires w_i proportional to 1/sigma_i.
    vols = np.array([1.0, 2.0, 4.0])
    sigma = np.diag(vols**2)
    result = risk_budget_weights(sigma)
    expected = inverse_volatility_weights(vols)
    np.testing.assert_allclose(result.weights, expected, atol=1e-6)
    assert result.converged


def test_risk_budget_weights_equal_variance_diagonal_is_equal_weight():
    sigma = np.eye(4)
    result = risk_budget_weights(sigma)
    np.testing.assert_allclose(result.weights, np.full(4, 0.25), atol=1e-8)


def test_risk_budget_weights_custom_budgets_shift_allocation():
    sigma = np.eye(2)
    result = risk_budget_weights(sigma, budgets=np.array([0.8, 0.2]))
    assert result.weights[0] > result.weights[1]


def test_risk_budget_weights_sums_to_one():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(5, 20))
    sigma = np.cov(a)
    result = risk_budget_weights(sigma)
    assert result.weights.sum() == pytest.approx(1.0, abs=1e-8)


def test_risk_budget_weights_rejects_bad_budgets():
    sigma = np.eye(3)
    with pytest.raises(ValueError):
        risk_budget_weights(sigma, budgets=np.array([0.5, 0.5]))
    with pytest.raises(ValueError):
        risk_budget_weights(sigma, budgets=np.array([0.5, 0.6, -0.1]))
    with pytest.raises(ValueError):
        risk_budget_weights(sigma, budgets=np.array([0.5, 0.3, 0.1]))


def test_risk_budget_weights_rejects_non_positive_diagonal():
    sigma = np.array([[0.0, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError):
        risk_budget_weights(sigma)


def test_risk_budget_weights_raises_numerical_error_when_iterations_too_low():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(6, 30))
    sigma = np.cov(a)
    with pytest.raises(NumericalError):
        risk_budget_weights(sigma, max_iterations=0)
