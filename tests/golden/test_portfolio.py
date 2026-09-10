"""Golden anchors for quant_core.portfolio."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.portfolio.diagnostics import validate_weights
from quant_core.portfolio.expected_returns import (
    black_litterman_posterior,
    ewma_expected_return,
    historical_mean_return,
)
from quant_core.portfolio.hrp import hierarchical_risk_parity_weights
from quant_core.portfolio.optimization import (
    maximum_sharpe_weights,
    mean_variance_weights,
    minimum_variance_weights,
    risk_budget_weights,
    tracking_error_weights,
)
from quant_core.portfolio.scaling import volatility_target_weights
from quant_core.portfolio.scoring import rank_weights, softmax_weights, zscore_weights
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
    assert_golden(
        "portfolio.inverse_volatility_weights",
        {"vols": [0.1, 0.2, 0.15, 0.3, 0.05]},
        list(result),
        rtol=RTOL,
        atol=ATOL,
    )


def _golden_covariance(seed, k):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(k, k * 4))
    return np.cov(a)


def test_golden_minimum_variance_weights():
    pytest.importorskip("cvxpy")
    sigma = _golden_covariance(801, k=5)
    result = minimum_variance_weights(sigma)
    assert_golden(
        "portfolio.minimum_variance_weights",
        {"seed": [801]},
        list(result.weights),
        rtol=SOLVER_RTOL,
        atol=SOLVER_ATOL,
    )


def test_golden_mean_variance_weights():
    pytest.importorskip("cvxpy")
    sigma = _golden_covariance(802, k=4)
    rng = np.random.default_rng(802)
    mu = rng.uniform(-0.05, 0.05, size=4)
    result = mean_variance_weights(mu, sigma, risk_aversion=2.5)
    assert_golden(
        "portfolio.mean_variance_weights",
        {"seed": [802]},
        list(result.weights),
        rtol=SOLVER_RTOL,
        atol=SOLVER_ATOL,
    )


def test_golden_risk_budget_weights():
    sigma = _golden_covariance(803, k=5)
    rng = np.random.default_rng(803)
    raw = rng.uniform(0.1, 1.0, size=5)
    budgets = raw / raw.sum()
    result = risk_budget_weights(sigma, budgets=budgets)
    assert_golden(
        "portfolio.risk_budget_weights",
        {"seed": [803]},
        list(result.weights),
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_maximum_sharpe_weights():
    pytest.importorskip("cvxpy")
    sigma = _golden_covariance(804, k=4)
    rng = np.random.default_rng(804)
    mu = rng.uniform(0.01, 0.1, size=4)
    result = maximum_sharpe_weights(mu, sigma)
    assert_golden(
        "portfolio.maximum_sharpe_weights",
        {"seed": [804]},
        list(result.weights),
        rtol=SOLVER_RTOL,
        atol=SOLVER_ATOL,
    )


def test_golden_tracking_error_weights():
    pytest.importorskip("cvxpy")
    sigma = _golden_covariance(805, k=4)
    rng = np.random.default_rng(805)
    mu = rng.uniform(-0.05, 0.05, size=4)
    benchmark = rng.dirichlet(np.ones(4))
    result = tracking_error_weights(mu, sigma, benchmark, risk_aversion=2.0)
    assert_golden(
        "portfolio.tracking_error_weights",
        {"seed": [805]},
        list(result.weights),
        rtol=SOLVER_RTOL,
        atol=SOLVER_ATOL,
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
        "portfolio.minimum_variance_weights_constrained",
        {"seed": [806]},
        list(result.weights),
        rtol=SOLVER_RTOL,
        atol=SOLVER_ATOL,
    )


def _golden_returns(seed, k, n=250):
    return np.random.default_rng(seed).normal(0.0004, 0.012, size=(n, k))


def test_golden_historical_and_ewma_expected_return():
    returns = _golden_returns(810, k=5)
    assert_golden(
        "portfolio.historical_mean_return",
        {"seed": 810},
        list(historical_mean_return(returns, periods_per_year=252)),
        rtol=RTOL,
        atol=ATOL,
    )
    assert_golden(
        "portfolio.ewma_expected_return",
        {"seed": 810},
        list(ewma_expected_return(returns, halflife=60.0, periods_per_year=252)),
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_black_litterman_posterior():
    sigma = _golden_covariance(811, k=4)
    market_weights = np.array([0.4, 0.3, 0.2, 0.1])
    # One absolute view (asset 0 returns 6%/yr) and one relative view
    # (asset 1 beats asset 2 by 2%/yr) -- a posterior that only ever sees
    # absolute views would not exercise the relative row of P.
    views_matrix = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, -1.0, 0.0]])
    views_returns = np.array([0.06, 0.02])
    views_uncertainty = np.array([0.0001, 0.0004])
    value = black_litterman_posterior(
        market_weights,
        sigma,
        risk_aversion=2.5,
        views_matrix=views_matrix,
        views_returns=views_returns,
        views_uncertainty=views_uncertainty,
        tau=0.05,
    )
    assert_golden("portfolio.black_litterman", {"seed": 811}, list(value), rtol=RTOL, atol=ATOL)


def test_golden_hierarchical_risk_parity_weights():
    sigma = _golden_covariance(812, k=6)
    result = hierarchical_risk_parity_weights(sigma)
    assert_golden(
        "portfolio.hrp_weights", {"seed": 812}, list(result.weights), rtol=RTOL, atol=ATOL
    )


def test_golden_volatility_target_weights():
    sigma = _golden_covariance(813, k=5)
    weights = np.array([0.3, 0.25, 0.2, 0.15, 0.1])
    value = volatility_target_weights(weights, sigma, target_volatility=0.10)
    assert_golden("portfolio.volatility_target", {"seed": 813}, list(value), rtol=RTOL, atol=ATOL)
    capped = volatility_target_weights(weights, sigma, target_volatility=0.10, max_leverage=0.5)
    assert_golden(
        "portfolio.volatility_target_capped", {"seed": 813}, list(capped), rtol=RTOL, atol=ATOL
    )


def test_golden_score_to_weight_maps():
    scores = pd.Series([2.0, -1.0, 0.5, 3.0, -2.5], index=list("abcde"))
    assert_golden(
        "portfolio.rank_weights",
        {"scores": list(scores)},
        list(rank_weights(scores)),
        rtol=RTOL,
        atol=ATOL,
    )
    assert_golden(
        "portfolio.softmax_weights",
        {"scores": list(scores)},
        list(softmax_weights(scores, temperature=1.5)),
        rtol=RTOL,
        atol=ATOL,
    )
    assert_golden(
        "portfolio.zscore_weights",
        {"scores": list(scores)},
        list(zscore_weights(scores, long_short=True)),
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_validate_weights():
    # Deliberately infeasible: over budget, one weight above the upper
    # bound, and a turnover above the limit -- freezing the residuals of a
    # *clean* weight vector would freeze four zeros.
    weights = np.array([0.5, 0.4, 0.25, -0.05])
    previous = np.array([0.25, 0.25, 0.25, 0.25])
    result = validate_weights(
        weights,
        weight_bounds=(0.0, 0.45),
        budget=1.0,
        previous_weights=previous,
        turnover_limit=0.1,
    )
    assert_golden(
        "portfolio.validate_weights",
        {"weights": list(weights), "previous": list(previous)},
        [
            result.budget_residual,
            result.bounds_violation,
            result.turnover,
            result.turnover_violation,
            float(result.is_feasible),
        ],
        rtol=RTOL,
        atol=ATOL,
    )
