"""Property tests for quant_core.portfolio.optimization."""

from __future__ import annotations

import numpy as np
import pytest

from quant_core.portfolio.optimization import (
    mean_variance_weights,
    minimum_variance_weights,
    risk_budget_weights,
)
from quant_core.risk.contribution import risk_contribution

cvxpy = pytest.importorskip("cvxpy")


def _random_covariance(seed, k):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(k, k * 4))
    return np.cov(a)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_minimum_variance_weights_sum_to_one_and_within_bounds(seed):
    sigma = _random_covariance(seed, k=5)
    result = minimum_variance_weights(sigma)
    assert result.weights.sum() == pytest.approx(1.0, abs=1e-5)
    assert (result.weights >= -1e-6).all()
    assert (result.weights <= 1.0 + 1e-6).all()


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_minimum_variance_weights_beats_equal_weight_variance(seed):
    sigma = _random_covariance(seed, k=5)
    result = minimum_variance_weights(sigma)
    equal = np.full(5, 0.2)
    min_var = result.weights @ sigma @ result.weights
    equal_var = equal @ sigma @ equal
    assert min_var <= equal_var + 1e-8


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_mean_variance_weights_sum_to_one_and_within_bounds(seed):
    rng = np.random.default_rng(seed)
    sigma = _random_covariance(seed, k=4)
    mu = rng.uniform(-0.05, 0.05, size=4)
    result = mean_variance_weights(mu, sigma, risk_aversion=2.0)
    assert result.weights.sum() == pytest.approx(1.0, abs=1e-5)
    assert (result.weights >= -1e-6).all()
    assert (result.weights <= 1.0 + 1e-6).all()


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_risk_budget_weights_matches_requested_budgets(seed):
    rng = np.random.default_rng(seed)
    k = 4
    sigma = _random_covariance(seed, k=k)
    raw = rng.uniform(0.1, 1.0, size=k)
    budgets = raw / raw.sum()
    result = risk_budget_weights(sigma, budgets=budgets)
    _, _, rc_pct = risk_contribution(result.weights, sigma)
    np.testing.assert_allclose(rc_pct, budgets, atol=1e-6)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_risk_budget_weights_sum_to_one_and_nonnegative(seed):
    sigma = _random_covariance(seed, k=6)
    result = risk_budget_weights(sigma)
    assert result.weights.sum() == pytest.approx(1.0, abs=1e-8)
    assert (result.weights > 0).all()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_risk_budget_weights_independent_of_asset_order(seed):
    sigma = _random_covariance(seed, k=4)
    perm = np.array([2, 0, 3, 1])
    result = risk_budget_weights(sigma)
    permuted_sigma = sigma[np.ix_(perm, perm)]
    permuted_result = risk_budget_weights(permuted_sigma)
    np.testing.assert_allclose(permuted_result.weights, result.weights[perm], atol=1e-8)
