"""Differential tests for quant_core.portfolio's cvxpy-based constrained
optimizers and black_litterman_posterior, against closed-form solutions
independently derived from each function's own documented objective.

Each solver's box/group/turnover constraints are given deliberately wide
bounds so they do not bind for the benign (well-conditioned covariance,
moderate expected returns) fixtures used here -- at that point the convex
program's solution is exactly the textbook unconstrained (except for the
budget constraint sum(w)=1) closed form, independently re-derived via the
Lagrangian/KKT conditions rather than by calling cvxpy a second time.
risk_budget_weights (no external solver, coordinate descent) is instead
checked against the first-order condition it is defined to satisfy: each
asset's fractional risk contribution should equal its target budget.

Requires the 'solver' extra (cvxpy); skipped via importorskip otherwise,
matching every other solver-dependent test in this repo.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("cvxpy")

from quant_core.portfolio.expected_returns import black_litterman_posterior
from quant_core.portfolio.optimization import (
    maximum_sharpe_weights,
    mean_variance_weights,
    minimum_variance_weights,
    risk_budget_weights,
    tracking_error_weights,
)

WIDE_BOUNDS = (-5.0, 5.0)


def _random_covariance(rng: np.random.Generator, n: int) -> np.ndarray:
    A = rng.normal(size=(n, n))
    sigma = A @ A.T / n + np.eye(n) * 0.05  # well-conditioned, positive-definite
    return sigma


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_minimum_variance_weights_matches_closed_form(seed):
    rng = np.random.default_rng(seed)
    n = 6
    sigma = _random_covariance(rng, n)

    result = minimum_variance_weights(sigma, weight_bounds=WIDE_BOUNDS)

    sigma_inv = np.linalg.inv(sigma)
    ones = np.ones(n)
    ref = sigma_inv @ ones / (ones @ sigma_inv @ ones)

    assert result.converged
    np.testing.assert_allclose(result.weights, ref, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_mean_variance_weights_matches_closed_form(seed):
    rng = np.random.default_rng(seed)
    n = 6
    sigma = _random_covariance(rng, n)
    mu = rng.normal(0.05, 0.03, size=n)
    risk_aversion = 3.0

    result = mean_variance_weights(
        mu, sigma, risk_aversion=risk_aversion, weight_bounds=WIDE_BOUNDS
    )

    sigma_inv = np.linalg.inv(sigma)
    ones = np.ones(n)
    A = ones @ sigma_inv @ ones
    gamma = (ones @ sigma_inv @ mu - risk_aversion) / A
    ref = (1.0 / risk_aversion) * sigma_inv @ (mu - gamma * ones)

    assert result.converged
    np.testing.assert_allclose(result.weights, ref, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_maximum_sharpe_weights_matches_closed_form_tangency_portfolio(seed):
    rng = np.random.default_rng(seed)
    n = 6
    sigma = _random_covariance(rng, n)
    # Positive risk premia so the unconstrained tangency solution is
    # long-only and comfortably inside WIDE_BOUNDS after normalization.
    mu = rng.uniform(0.03, 0.12, size=n)
    risk_free = 0.01

    result = maximum_sharpe_weights(mu, sigma, risk_free=risk_free, weight_bounds=WIDE_BOUNDS)

    sigma_inv = np.linalg.inv(sigma)
    excess = mu - risk_free
    raw = sigma_inv @ excess
    ref = raw / raw.sum()

    assert result.converged
    # Looser than the other closed-form comparisons in this file: this
    # solver reformulates the (non-convex) Sharpe-ratio objective via
    # Cornuejols & Tutuncu's y=k*w change of variables (see the
    # function's own docstring) and recovers w=y/k, which amplifies the
    # underlying SOCP solver's own achieved tolerance more than the
    # plain QPs the other tests here compare against. Observed residual
    # is ~1e-3 relative, not the ~1e-8 float-noise level of a pure
    # formula mismatch.
    np.testing.assert_allclose(result.weights, ref, rtol=2e-3, atol=1e-5)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_tracking_error_weights_matches_closed_form(seed):
    rng = np.random.default_rng(seed)
    n = 6
    sigma = _random_covariance(rng, n)
    mu = rng.normal(0.05, 0.03, size=n)
    benchmark = rng.dirichlet(np.ones(n))
    risk_aversion = 4.0

    result = tracking_error_weights(
        mu, sigma, benchmark, risk_aversion=risk_aversion, weight_bounds=WIDE_BOUNDS
    )

    sigma_inv = np.linalg.inv(sigma)
    ones = np.ones(n)
    A = ones @ sigma_inv @ ones
    gamma = (ones @ sigma_inv @ mu) / A
    active_ref = (1.0 / risk_aversion) * sigma_inv @ (mu - gamma * ones)
    ref = benchmark + active_ref

    assert result.converged
    np.testing.assert_allclose(result.weights, ref, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_risk_budget_weights_satisfies_its_own_first_order_condition(seed):
    """Not an independent re-implementation of Spinu's coordinate-descent
    solve (that would just be re-running the same algorithm) -- instead,
    a genuine correctness check of the condition the docstring says the
    result satisfies: each asset's fractional risk contribution
    w_i*(Sigma w)_i / (w'Sigma w) equals its target budget.
    """
    rng = np.random.default_rng(seed)
    n = 5
    sigma = _random_covariance(rng, n)
    budgets = rng.dirichlet(np.ones(n))

    result = risk_budget_weights(sigma, budgets=budgets)
    w = result.weights
    portfolio_var = w @ sigma @ w
    marginal_contrib = sigma @ w
    fractional_contrib = w * marginal_contrib / portfolio_var

    np.testing.assert_allclose(fractional_contrib, budgets, rtol=1e-4, atol=1e-6)
    assert result.converged


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_black_litterman_posterior_matches_independent_solve_path(seed):
    """He & Litterman (1999)'s standard closed form, re-derived via
    np.linalg.solve on the block system (not np.linalg.inv composed the
    same way quant_core's own implementation does it internally)."""
    rng = np.random.default_rng(seed)
    n, k = 6, 2
    sigma = _random_covariance(rng, n)
    market_weights = rng.dirichlet(np.ones(n))
    risk_aversion = 2.5
    tau = 0.03
    P = rng.normal(size=(k, n))
    Q = rng.normal(0.02, 0.01, size=k)
    omega_diag = rng.uniform(0.001, 0.01, size=k)

    ours = black_litterman_posterior(
        market_weights,
        sigma,
        risk_aversion=risk_aversion,
        views_matrix=P,
        views_returns=Q,
        views_uncertainty=omega_diag,
        tau=tau,
    )

    pi = risk_aversion * sigma @ market_weights
    tau_sigma_inv = np.linalg.inv(tau * sigma)
    omega_inv = np.diag(1.0 / omega_diag)
    lhs = tau_sigma_inv + P.T @ omega_inv @ P
    rhs = tau_sigma_inv @ pi + P.T @ omega_inv @ Q
    ref = np.linalg.solve(lhs, rhs)

    np.testing.assert_allclose(ours, ref, rtol=1e-8, atol=1e-10)
