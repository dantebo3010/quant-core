"""Vectorized reference backtests: combine weights, returns, and an
optional cost model into a return/NAV/turnover path -- a thin composition
over :mod:`quant_core.evaluation.performance`, not a new execution engine
(docs/domains/10-backtest.md: "本模块是薄组合层...删除它不应影响其他算法
模块").
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd

from quant_core._results import BacktestResult
from quant_core.evaluation.performance import cumulative_nav


def backtest_weights(
    weights: pd.DataFrame,
    returns: pd.DataFrame,
    *,
    lag: int = 1,
    cost_model: Callable[[pd.Series], pd.Series] | None = None,
) -> BacktestResult:
    """Portfolio return path from a weights matrix and a returns matrix.

    ``weights`` is shifted forward by ``lag`` periods before being applied
    to ``returns`` (default ``1``: a weight decided using data known at
    period ``t`` is not realized until period ``t+1``'s return -- no
    look-ahead). ``lag=0`` means the weight already represents what is
    held *during* the period it is dated (e.g. after
    :func:`rebalance_backtest`'s own forward-fill), not a same-period
    decision.

    ``cost_model``, if given, is called with the per-period one-way
    turnover series and must return a per-period cost series (same
    convention as a return -- a positive cost subtracts from
    ``gross_returns``); ``None`` means no costs.

    Raises
    ------
    ValueError
        If ``weights`` and ``returns`` do not share the same index and
        columns.
    """
    if not weights.index.equals(returns.index):
        raise ValueError("backtest_weights: weights and returns must share the same index")
    if not weights.columns.equals(returns.columns):
        raise ValueError("backtest_weights: weights and returns must share the same columns")

    shifted = weights.shift(lag).fillna(0.0) if lag != 0 else weights.fillna(0.0)
    gross_returns = (shifted * returns).sum(axis=1)
    # The first period has no prior period to diff against; treated as
    # 0 turnover (not a diff from an assumed all-cash start), matching
    # evaluation.performance.turnover's own convention.
    turnover_series = shifted.diff().abs().sum(axis=1).fillna(0.0) / 2.0

    if cost_model is not None:
        costs = cost_model(turnover_series)
        net_returns = gross_returns - costs
    else:
        net_returns = gross_returns

    nav = cumulative_nav(net_returns)
    return BacktestResult(gross_returns=gross_returns, net_returns=net_returns, nav=nav, turnover=turnover_series)


def rebalance_backtest(
    prices: pd.DataFrame,
    target_weights: pd.DataFrame,
    *,
    frequency: str,
    cost_model: Callable[[pd.Series], pd.Series] | None = None,
) -> BacktestResult:
    """Backtest where ``target_weights`` gives target weights at whatever
    dates it is defined; those are resampled to ``frequency`` (a pandas
    offset alias, e.g. ``"ME"`` or ``"W"`` -- the last available target
    within each period is the one used), then held with drift (via
    :func:`backtest_weights` with ``lag=0``, since forward-filling already
    encodes "this is what's held during this period") until the next
    rebalance point.

    Per-period returns come from ``prices.pct_change()``, so ``prices``
    must be a price panel (not already a returns panel) sharing
    ``target_weights``' columns.
    """
    returns = prices.pct_change().fillna(0.0)
    rebalance_points = target_weights.resample(frequency).last().dropna(how="all")
    full_weights = rebalance_points.reindex(prices.index).ffill().reindex(columns=prices.columns).fillna(0.0)
    return backtest_weights(full_weights, returns, lag=0, cost_model=cost_model)
