"""Differential tests for quant_core.portfolio's non-solver 'none'-oracle
functions against independent hand-derived reference formulas. None of
equal_weight/validate_weights/historical_mean_return/ewma_expected_return/
rank_weights/zscore_weights/softmax_weights/volatility_target_weights has
a third-party library computing the exact same quantity under any name --
each is checked against its own docstring's formula, computed via a
mechanically different path (raw numpy reductions, not quant_core's own
pandas-groupby/rank machinery).

The cvxpy-based constrained optimizers (minimum_variance_weights,
mean_variance_weights, maximum_sharpe_weights, tracking_error_weights,
risk_budget_weights) and black_litterman_posterior are covered separately
in test_optimization_vs_closed_form.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.portfolio.diagnostics import validate_weights
from quant_core.portfolio.expected_returns import ewma_expected_return, historical_mean_return
from quant_core.portfolio.scaling import volatility_target_weights
from quant_core.portfolio.scoring import rank_weights, softmax_weights, zscore_weights
from quant_core.portfolio.weights import equal_weight


def test_equal_weight_matches_manual_formula():
    for n in (1, 2, 5, 37):
        ours = equal_weight(n)
        np.testing.assert_allclose(ours, np.full(n, 1.0 / n))
        assert ours.sum() == pytest.approx(1.0)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_validate_weights_matches_manual_residuals(seed):
    rng = np.random.default_rng(seed)
    n = 10
    w = rng.dirichlet(np.ones(n)) * 1.05  # slightly over-budget on purpose
    group_membership = rng.choice(["g1", "g2"], size=n)
    group_bounds = {"g1": (0.1, 0.6), "g2": (0.1, 0.6)}
    previous = rng.dirichlet(np.ones(n))

    result = validate_weights(
        w,
        weight_bounds=(0.0, 0.3),
        group_membership=group_membership,
        group_bounds=group_bounds,
        previous_weights=previous,
        turnover_limit=0.5,
    )

    ref_budget_residual = abs(w.sum() - 1.0)
    ref_bounds_violation = max(0.0, max(np.clip(0.0 - w, 0, None) + np.clip(w - 0.3, 0, None)))
    ref_turnover = float(np.sum(np.abs(w - previous)) / 2.0)
    ref_group = {}
    for g in ("g1", "g2"):
        total = float(w[group_membership == g].sum())
        lo, hi = group_bounds[g]
        ref_group[g] = max(0.0, lo - total, total - hi)

    assert result.budget_residual == pytest.approx(ref_budget_residual)
    assert result.bounds_violation == pytest.approx(ref_bounds_violation)
    assert result.turnover == pytest.approx(ref_turnover)
    for g, v in ref_group.items():
        assert result.group_violations[g] == pytest.approx(v)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_historical_mean_return_matches_manual_formula(seed):
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0005, 0.02, size=(120, 6))
    ours = historical_mean_return(returns, periods_per_year=252)
    ref = np.array([sum(returns[:, j]) / returns.shape[0] for j in range(6)]) * 252
    np.testing.assert_allclose(ours, ref, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_ewma_expected_return_matches_manual_formula(seed):
    rng = np.random.default_rng(seed)
    n, k = 80, 4
    returns = rng.normal(0.0003, 0.015, size=(n, k))
    halflife = 20.0
    ours = ewma_expected_return(returns, halflife=halflife, periods_per_year=252)

    lam = 0.5 ** (1.0 / halflife)
    ages = np.array([n - 1 - i for i in range(n)])  # row 0 oldest -> largest age
    w = lam**ages
    w = w / w.sum()
    ref = np.array([sum(w[i] * returns[i, j] for i in range(n)) for j in range(k)]) * 252
    np.testing.assert_allclose(ours, ref, rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_rank_weights_matches_manual_formula(seed):
    rng = np.random.default_rng(seed)
    scores = pd.Series(rng.normal(size=15))

    long_only = rank_weights(scores, long_only=True)
    ranks = scores.rank(method="average").to_numpy()
    ref_long = ranks / ranks.sum()
    np.testing.assert_allclose(long_only, ref_long, rtol=1e-10)

    long_short = rank_weights(scores, long_only=False)
    centered = ranks - ranks.mean()
    ref_short = centered / np.abs(centered).sum()
    np.testing.assert_allclose(long_short, ref_short, rtol=1e-10)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_zscore_weights_matches_manual_formula(seed):
    rng = np.random.default_rng(seed)
    scores = pd.Series(rng.normal(size=20))

    long_short = zscore_weights(scores, long_short=True)
    z = (scores.to_numpy() - scores.mean()) / scores.std(ddof=0)
    ref_ls = z / np.abs(z).sum()
    np.testing.assert_allclose(long_short, ref_ls, rtol=1e-9)

    long_only = zscore_weights(scores, long_short=False)
    z_clipped = np.clip(z, 0, None)
    ref_lo = z_clipped / z_clipped.sum()
    np.testing.assert_allclose(long_only, ref_lo, rtol=1e-9)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_softmax_weights_matches_manual_formula(seed):
    rng = np.random.default_rng(seed)
    scores = pd.Series(rng.normal(size=12))
    temperature = 0.7

    ours = softmax_weights(scores, temperature=temperature)
    raw = scores.to_numpy()
    exp_scores = np.exp(raw / temperature)
    ref = exp_scores / exp_scores.sum()
    np.testing.assert_allclose(ours, ref, rtol=1e-9)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_volatility_target_weights_matches_manual_formula(seed):
    rng = np.random.default_rng(seed)
    n = 8
    weights = rng.dirichlet(np.ones(n))
    A = rng.normal(size=(n, n))
    sigma = A @ A.T

    current_vol = float(np.sqrt(weights @ sigma @ weights))
    target = current_vol * 1.5

    ours = volatility_target_weights(weights, sigma, target_volatility=target)
    ref = weights * (target / current_vol)
    np.testing.assert_allclose(ours, ref, rtol=1e-9)

    # max_leverage caps the scale factor
    capped = volatility_target_weights(weights, sigma, target_volatility=target, max_leverage=1.1)
    ref_capped = weights * min(target / current_vol, 1.1)
    np.testing.assert_allclose(capped, ref_capped, rtol=1e-9)
