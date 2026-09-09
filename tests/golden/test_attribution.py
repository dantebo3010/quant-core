"""Golden anchors for quant_core.attribution."""

from __future__ import annotations

import numpy as np

from quant_core.attribution.brinson import brinson_attribution
from quant_core.attribution.factor import factor_return_attribution
from tests.golden._harness import assert_golden

RTOL = 1e-10
ATOL = 1e-12


def test_golden_brinson_attribution():
    rng = np.random.default_rng(1301)
    n_periods, n_groups = 24, 4
    portfolio_weights = rng.dirichlet(np.ones(n_groups), size=n_periods)
    benchmark_weights = rng.dirichlet(np.ones(n_groups), size=n_periods)
    portfolio_returns = rng.normal(0.004, 0.03, size=(n_periods, n_groups))
    benchmark_returns = rng.normal(0.003, 0.03, size=(n_periods, n_groups))
    result = brinson_attribution(
        portfolio_weights, benchmark_weights, portfolio_returns, benchmark_returns
    )
    assert_golden(
        "attribution.brinson",
        {"seed": 1301},
        [
            result.total_return,
            result.allocation_return,
            result.selection_return,
            result.interaction_return,
            *[float(x) for x in result.allocation_by_group],
            *[float(x) for x in result.selection_by_group],
            *[float(x) for x in result.interaction_by_group],
        ],
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_factor_return_attribution():
    rng = np.random.default_rng(1302)
    n_periods, n_factors = 250, 3
    factor_returns = rng.normal(0.0003, 0.008, size=(n_periods, n_factors))
    true_betas = np.array([1.1, -0.4, 0.25])
    portfolio_returns = factor_returns @ true_betas + rng.normal(0.0002, 0.004, size=n_periods)
    result = factor_return_attribution(
        portfolio_returns, factor_returns, periods_per_year=252, risk_free_rate=0.02
    )
    assert_golden(
        "attribution.factor_return",
        {"seed": 1302},
        [
            result.alpha_annualized,
            *[float(x) for x in result.factor_loadings],
            *[float(x) for x in result.factor_contributions],
            result.r_squared,
            result.residual_volatility,
        ],
        rtol=RTOL,
        atol=ATOL,
    )
