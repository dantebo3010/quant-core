"""Golden anchors for quant_core.portfolio."""

from __future__ import annotations

import numpy as np
import pytest

from quant_core.portfolio.optimization import (
    maximum_sharpe_weights,
    mean_variance_weights,
    minimum_variance_weights,
    risk_budget_weights,
    tracking_error_weights,
)
from quant_core.portfolio.weights import equal_weight, inverse_volatility_weights
from tests.golden._harness import assert_golden

RTOL = 1e-9
ATOL = 1e-12

# minimum_variance_weights and mean_variance_weights are cvxpy-backed (the
# optional 'solver' extra); their golden tolerance is looser than the rest
# of this file's since different cvxpy/OSQP versions can converge to
# slightly different points within solver tolerance.
SOLVER_RTOL = 1e-5
SOLVER_ATOL = 1e-6


def test_golden_equal_weight():
    result = equal_weight(7)
    assert_golden("portfolio.equal_weight", {"n": 7}, list(result), rtol=RTOL, atol=ATOL)


def test_golden_inverse_volatility_weights():
    vols = np.array([0.1, 0.2, 0.15, 0.3, 0.05])
    result = inverse_volatility_weights(vols)
    assert_golden("portfolio.inverse_volatility_weights", {"vols": [0.1, 0.2, 0.15, 0.3, 0.05]}, list(result), rtol=RTOL, atol=ATOL)


def _golden_covariance(seed, k):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(k, k * 4))
    return np.cov(a)


def test_golden_minimum_variance_weights():
    pytest.importorskip("cvxpy")
    sigma = _golden_covariance(801, k=5)
    result = minimum_variance_weights(sigma)
    assert_golden(
        "portfolio.minimum_variance_weights", {"seed": [801]}, list(result.weights),
        rtol=SOLVER_RTOL, atol=SOLVER_ATOL,
    )


def test_golden_mean_variance_weights():
    pytest.importorskip("cvxpy")
    sigma = _golden_covariance(802, k=4)
    rng = np.random.default_rng(802)
    mu = rng.uniform(-0.05, 0.05, size=4)
    result = mean_variance_weights(mu, sigma, risk_aversion=2.5)
    assert_golden(
        "portfolio.mean_variance_weights", {"seed": [802]}, list(result.weights),
        rtol=SOLVER_RTOL, atol=SOLVER_ATOL,
    )


def test_golden_risk_budget_weights():
    sigma = _golden_covariance(803, k=5)
    rng = np.random.default_rng(803)
    raw = rng.uniform(0.1, 1.0, size=5)
    budgets = raw / raw.sum()
    result = risk_budget_weights(sigma, budgets=budgets)
    assert_golden(
        "portfolio.risk_budget_weights", {"seed": [803]}, list(result.weights), rtol=RTOL, atol=ATOL,
    )


def test_golden_maximum_sharpe_weights():
    pytest.importorskip("cvxpy")
    sigma = _golden_covariance(804, k=4)
    rng = np.random.default_rng(804)
    mu = rng.uniform(0.01, 0.1, size=4)
    result = maximum_sharpe_weights(mu, sigma)
    assert_golden(
        "portfolio.maximum_sharpe_weights", {"seed": [804]}, list(result.weights),
        rtol=SOLVER_RTOL, atol=SOLVER_ATOL,
    )


def test_golden_tracking_error_weights():
    pytest.importorskip("cvxpy")
    sigma = _golden_covariance(805, k=4)
    rng = np.random.default_rng(805)
    mu = rng.uniform(-0.05, 0.05, size=4)
    benchmark = rng.dirichlet(np.ones(4))
    result = tracking_error_weights(mu, sigma, benchmark, risk_aversion=2.0)
    assert_golden(
        "portfolio.tracking_error_weights", {"seed": [805]}, list(result.weights),
        rtol=SOLVER_RTOL, atol=SOLVER_ATOL,
    )


def test_golden_minimum_variance_weights_with_group_and_turnover_constraints():
    pytest.importorskip("cvxpy")
    sigma = _golden_covariance(806, k=6)
    membership = np.array(["a"] * 3 + ["b"] * 3)
    rng = np.random.default_rng(806)
    previous = rng.dirichlet(np.ones(6))
    result = minimum_variance_weights(
        sigma,
        group_membership=membership,
        group_bounds={"a": (0.2, 0.5), "b": (0.5, 0.8)},
        previous_weights=previous,
        turnover_limit=0.3,
    )
    assert_golden(
        "portfolio.minimum_variance_weights_constrained", {"seed": [806]}, list(result.weights),
        rtol=SOLVER_RTOL, atol=SOLVER_ATOL,
    )
