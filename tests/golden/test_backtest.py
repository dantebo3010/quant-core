"""Golden anchors for quant_core.backtest.

``backtest_weights`` and ``rebalance_backtest`` are the two functions in
this package whose output a research conclusion is read straight off, and
both carry documented conventions that are choices rather than
derivations: the ``lag=1`` no-lookahead default, one-way turnover, and
(for ``rebalance_backtest``) holding with drift between rebalances while
reporting turnover only on scheduled rebalance days. Freezing the whole
NAV/turnover path is what makes a change to any of those visible.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core.backtest.comparison import compare_paths, reconcile_vectorized_and_event_results
from quant_core.backtest.folding import fold_events
from quant_core.backtest.vectorized import backtest_weights, rebalance_backtest
from tests.golden._harness import assert_golden

RTOL = 1e-10
ATOL = 1e-12


def _prices() -> pd.DataFrame:
    rng = np.random.default_rng(1201)
    dates = pd.bdate_range("2024-01-01", periods=90)
    symbols = ["A", "B", "C"]
    steps = rng.normal(0.0004, 0.012, size=(len(dates), len(symbols)))
    return pd.DataFrame(100.0 * np.exp(np.cumsum(steps, axis=0)), index=dates, columns=symbols)


def _targets(prices: pd.DataFrame) -> pd.DataFrame:
    # A target that actually changes over time, so turnover is not frozen
    # as a column of zeros.
    momentum = prices.pct_change(20)
    ranks = momentum.rank(axis=1, ascending=False)
    targets = (ranks <= 2).astype(float)
    return targets.div(targets.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)


def test_golden_backtest_weights():
    prices = _prices()
    returns = prices.pct_change().fillna(0.0)
    result = backtest_weights(_targets(prices), returns, lag=1)
    assert_golden("backtest.weights_nav", {"seed": 1201}, result.nav, rtol=RTOL, atol=ATOL)
    assert_golden(
        "backtest.weights_turnover", {"seed": 1201}, result.turnover, rtol=RTOL, atol=ATOL
    )


def test_golden_backtest_weights_with_costs():
    prices = _prices()
    returns = prices.pct_change().fillna(0.0)
    # 30 bps of one-way turnover, the stress-cost panel objective 01 names.
    result = backtest_weights(
        _targets(prices), returns, lag=1, cost_model=lambda turnover: turnover * 0.0030
    )
    assert_golden(
        "backtest.weights_net_returns", {"seed": 1201}, result.net_returns, rtol=RTOL, atol=ATOL
    )


def test_golden_rebalance_backtest_monthly():
    prices = _prices()
    result = rebalance_backtest(prices, _targets(prices), frequency="ME")
    assert_golden(
        "backtest.rebalance_nav", {"seed": 1201, "freq": "ME"}, result.nav, rtol=RTOL, atol=ATOL
    )
    assert_golden(
        "backtest.rebalance_turnover",
        {"seed": 1201, "freq": "ME"},
        result.turnover,
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_fold_events():
    # fold_events has no financial semantics of its own, so the anchor
    # pins the fold itself: a running sum with a snapshot per event.
    def transition(state: float, event: float) -> tuple[float, float]:
        new_state = state * (1.0 + event)
        return new_state, new_state

    events = list(np.random.default_rng(1202).normal(0.0, 0.01, size=25))
    final, snapshots = fold_events(1.0, events, transition)
    assert_golden("backtest.fold_events", {"seed": 1202}, [*snapshots, final], rtol=RTOL, atol=ATOL)


def test_golden_compare_paths():
    index = pd.bdate_range("2024-01-01", periods=30)
    rng = np.random.default_rng(1203)
    a = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.001, 0.01, 30))), index=index)
    b = pd.Series(50.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, 30))), index=index)
    compared = compare_paths(a, b, normalize=True)
    assert_golden("backtest.compare_paths", {"seed": 1203}, compared, rtol=RTOL, atol=ATOL)


def test_golden_reconcile_vectorized_and_event_results():
    index = pd.bdate_range("2024-01-01", periods=30)
    rng = np.random.default_rng(1204)
    vectorized = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.001, 0.01, 30))), index=index)
    # A path that drifts away from the vectorized one at a known rate, so
    # the frozen max_abs_diff is a real number rather than machine noise.
    event_driven = vectorized * (1.0 + np.linspace(0.0, 0.004, 30))
    loose = reconcile_vectorized_and_event_results(vectorized, event_driven, tolerance=1.0)
    tight = reconcile_vectorized_and_event_results(vectorized, event_driven, tolerance=1e-6)
    assert_golden(
        "backtest.reconciliation",
        {"seed": 1204},
        [
            float(loose.matches),
            loose.max_abs_diff,
            float(loose.n_compared),
            float(tight.matches),
        ],
        rtol=RTOL,
        atol=ATOL,
    )
