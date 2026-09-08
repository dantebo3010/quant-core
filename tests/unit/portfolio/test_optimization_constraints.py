"""Unit tests for maximum_sharpe_weights, tracking_error_weights, and the
group-exposure/turnover constraint extensions shared across the QP-based
optimizers in quant_core.portfolio.optimization.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest

from quant_core.exceptions import InfeasibleError, NumericalError
from quant_core.portfolio.optimization import (
    maximum_sharpe_weights,
    mean_variance_weights,
    minimum_variance_weights,
    tracking_error_weights,
)

cvxpy = pytest.importorskip("cvxpy")


# --------------------------------------------------------------------------
# maximum_sharpe_weights
# --------------------------------------------------------------------------


def test_maximum_sharpe_weights_matches_analytic_tangency_portfolio_unconstrained():
    # Unconstrained (bounds wide enough not to bind), the tangency
    # portfolio has a closed form: w = Sigma^-1(mu-rf) / sum(Sigma^-1(mu-rf)).
    sigma = np.array([[0.04, 0.01], [0.01, 0.09]])
    mu = np.array([0.08, 0.12])
    result = maximum_sharpe_weights(mu, sigma, weight_bounds=(-10.0, 10.0))
    inv = np.linalg.inv(sigma)
    raw = inv @ mu
    expected = raw / raw.sum()
    np.testing.assert_allclose(result.weights, expected, atol=1e-4)


def test_maximum_sharpe_weights_sums_to_one():
    sigma = np.array([[0.04, 0.0], [0.0, 0.09]])
    mu = np.array([0.05, 0.15])
    result = maximum_sharpe_weights(mu, sigma)
    assert result.weights.sum() == pytest.approx(1.0, abs=1e-5)


def test_maximum_sharpe_weights_beats_equal_weight_sharpe():
    rng = np.random.default_rng(3)
    k = 4
    a = rng.normal(size=(k, k * 4))
    sigma = np.cov(a)
    mu = rng.uniform(0.02, 0.15, size=k)
    result = maximum_sharpe_weights(mu, sigma)
    equal = np.full(k, 1.0 / k)
    equal_ret = equal @ mu
    equal_vol = np.sqrt(equal @ sigma @ equal)
    equal_sharpe = equal_ret / equal_vol
    assert result.objective_value >= equal_sharpe - 1e-8


def test_maximum_sharpe_weights_respects_weight_bounds():
    sigma = np.eye(2)
    mu = np.array([0.2, 0.01])
    result = maximum_sharpe_weights(mu, sigma, weight_bounds=(0.3, 0.7))
    assert result.weights[0] <= 0.7 + 1e-6
    assert result.weights[1] >= 0.3 - 1e-6


def test_maximum_sharpe_weights_raises_numerical_error_without_solver_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "cvxpy", None)
    with pytest.raises(NumericalError, match="solver"):
        maximum_sharpe_weights(np.array([0.1, 0.1]), np.eye(2))


def test_maximum_sharpe_weights_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        maximum_sharpe_weights(np.zeros(3), np.eye(2))


# --------------------------------------------------------------------------
# tracking_error_weights
# --------------------------------------------------------------------------


def test_tracking_error_weights_zero_active_return_matches_benchmark():
    sigma = np.array([[0.04, 0.0], [0.0, 0.09]])
    benchmark = np.array([0.6, 0.4])
    result = tracking_error_weights(np.zeros(2), sigma, benchmark, risk_aversion=5.0)
    np.testing.assert_allclose(result.weights, benchmark, atol=1e-5)


def test_tracking_error_weights_tilts_toward_higher_active_return():
    sigma = np.eye(2)
    benchmark = np.array([0.5, 0.5])
    result = tracking_error_weights(np.array([0.0, 0.1]), sigma, benchmark, risk_aversion=1.0)
    assert result.weights[1] > benchmark[1]


def test_tracking_error_weights_rejects_benchmark_not_summing_to_one():
    with pytest.raises(ValueError):
        tracking_error_weights(np.zeros(2), np.eye(2), np.array([0.5, 0.6]), risk_aversion=1.0)


def test_tracking_error_weights_sums_to_one():
    sigma = np.array([[0.04, 0.01], [0.01, 0.09]])
    benchmark = np.array([0.3, 0.7])
    result = tracking_error_weights(np.array([0.05, 0.03]), sigma, benchmark, risk_aversion=2.0)
    assert result.weights.sum() == pytest.approx(1.0, abs=1e-5)


def test_tracking_error_weights_raises_numerical_error_without_solver_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "cvxpy", None)
    with pytest.raises(NumericalError, match="solver"):
        tracking_error_weights(np.zeros(2), np.eye(2), np.array([0.5, 0.5]), risk_aversion=1.0)


# --------------------------------------------------------------------------
# group_membership / group_bounds
# --------------------------------------------------------------------------


def test_minimum_variance_weights_group_bounds_are_respected():
    sigma = np.eye(4)
    membership = np.array(["a", "a", "b", "b"])
    result = minimum_variance_weights(
        sigma, group_membership=membership, group_bounds={"a": (0.6, 1.0), "b": (0.0, 0.4)}
    )
    group_a = result.weights[0] + result.weights[1]
    group_b = result.weights[2] + result.weights[3]
    assert group_a == pytest.approx(0.6, abs=1e-4)
    assert group_b == pytest.approx(0.4, abs=1e-4)


def test_mean_variance_weights_group_bounds_infeasible_raises():
    sigma = np.eye(2)
    membership = np.array(["a", "b"])
    with pytest.raises(InfeasibleError):
        mean_variance_weights(
            np.zeros(2), sigma, risk_aversion=1.0,
            group_membership=membership, group_bounds={"a": (0.6, 1.0), "b": (0.6, 1.0)},
        )


def test_group_membership_requires_group_bounds():
    sigma = np.eye(2)
    with pytest.raises(ValueError):
        minimum_variance_weights(sigma, group_membership=np.array(["a", "b"]))


def test_group_bounds_requires_group_membership():
    sigma = np.eye(2)
    with pytest.raises(ValueError):
        minimum_variance_weights(sigma, group_bounds={"a": (0.0, 1.0)})


def test_group_bounds_rejects_unknown_group():
    sigma = np.eye(2)
    with pytest.raises(ValueError):
        minimum_variance_weights(
            sigma, group_membership=np.array(["a", "a"]), group_bounds={"b": (0.0, 1.0)}
        )


# --------------------------------------------------------------------------
# previous_weights / turnover_limit
# --------------------------------------------------------------------------


def test_minimum_variance_weights_turnover_limit_binds():
    sigma = np.array([[1.0, 0.0], [0.0, 100.0]])  # unconstrained min-var is far from previous
    previous = np.array([0.5, 0.5])
    result = minimum_variance_weights(sigma, previous_weights=previous, turnover_limit=0.1)
    turnover = float(np.sum(np.abs(result.weights - previous)) / 2.0)
    assert turnover <= 0.1 + 1e-6


def test_minimum_variance_weights_turnover_limit_zero_forces_previous_weights():
    sigma = np.array([[1.0, 0.0], [0.0, 100.0]])
    previous = np.array([0.5, 0.5])
    result = minimum_variance_weights(sigma, previous_weights=previous, turnover_limit=0.0)
    np.testing.assert_allclose(result.weights, previous, atol=1e-5)


def test_previous_weights_requires_turnover_limit():
    sigma = np.eye(2)
    with pytest.raises(ValueError):
        minimum_variance_weights(sigma, previous_weights=np.array([0.5, 0.5]))


def test_turnover_limit_requires_previous_weights():
    sigma = np.eye(2)
    with pytest.raises(ValueError):
        minimum_variance_weights(sigma, turnover_limit=0.1)


def test_maximum_sharpe_weights_turnover_limit_binds():
    sigma = np.eye(2)
    mu = np.array([0.3, 0.01])  # pulls hard toward asset 0
    previous = np.array([0.5, 0.5])
    result = maximum_sharpe_weights(mu, sigma, previous_weights=previous, turnover_limit=0.05)
    turnover = float(np.sum(np.abs(result.weights - previous)) / 2.0)
    assert turnover <= 0.05 + 1e-4
