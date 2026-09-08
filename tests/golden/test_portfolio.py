"""Golden anchors for quant_core.portfolio."""

from __future__ import annotations

import numpy as np
import pytest

from quant_core.portfolio.optimization import (
    mean_variance_weights,
    minimum_variance_weights,
    risk_budget_weights,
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
