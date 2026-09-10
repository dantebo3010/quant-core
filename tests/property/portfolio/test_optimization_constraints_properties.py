"""Property tests for maximum_sharpe_weights, tracking_error_weights, and
the group/turnover constraint extensions.
"""

from __future__ import annotations

import numpy as np
import pytest

from quant_core.portfolio.diagnostics import validate_weights
from quant_core.portfolio.optimization import (
    maximum_sharpe_weights,
    minimum_variance_weights,
    tracking_error_weights,
)

cvxpy = pytest.importorskip("cvxpy")


def _random_covariance(seed, k):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(k, k * 4))
    return np.cov(a)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_maximum_sharpe_weights_feasible_per_validate_weights(seed):
    rng = np.random.default_rng(seed)
    sigma = _random_covariance(seed, k=4)
    mu = rng.uniform(0.01, 0.1, size=4)
    result = maximum_sharpe_weights(mu, sigma)
    validation = validate_weights(result.weights)
    assert validation.is_feasible


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_tracking_error_weights_active_weight_sums_to_zero(seed):
    rng = np.random.default_rng(seed)
    sigma = _random_covariance(seed, k=4)
    mu = rng.uniform(-0.05, 0.05, size=4)
    benchmark = rng.dirichlet(np.ones(4))
    result = tracking_error_weights(mu, sigma, benchmark, risk_aversion=2.0)
    active = result.weights - benchmark
    assert active.sum() == pytest.approx(0.0, abs=1e-5)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_minimum_variance_weights_group_bounds_hold_under_validate_weights(seed):
    sigma = _random_covariance(seed, k=6)
    membership = np.array(["a"] * 3 + ["b"] * 3)
    group_bounds = {"a": (0.2, 0.5), "b": (0.5, 0.8)}
    result = minimum_variance_weights(sigma, group_membership=membership, group_bounds=group_bounds)
    validation = validate_weights(
        result.weights, group_membership=membership, group_bounds=group_bounds
    )
    assert validation.is_feasible


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_minimum_variance_weights_turnover_limit_never_exceeded(seed):
    rng = np.random.default_rng(seed)
    sigma = _random_covariance(seed, k=5)
    previous = rng.dirichlet(np.ones(5))
    for limit in (0.0, 0.05, 0.2, 1.0):
        result = minimum_variance_weights(sigma, previous_weights=previous, turnover_limit=limit)
        turnover = float(np.sum(np.abs(result.weights - previous)) / 2.0)
        assert turnover <= limit + 1e-5
