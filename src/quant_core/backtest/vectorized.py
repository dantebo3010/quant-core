"""Vectorized reference backtests: combine weights, returns, and an
optional cost model into a return/NAV/turnover path -- a thin composition
over :mod:`quant_core.evaluation.performance`, not a new execution engine
(docs/domains/10-backtest.md: "本模块是薄组合层...删除它不应影响其他算法
模块").
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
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
    return BacktestResult(
        gross_returns=gross_returns, net_returns=net_returns, nav=nav, turnover=turnover_series
    )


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
    within each period is the one used), then genuinely *held with drift*
    until the next rebalance point: between rebalances, each asset's
    dollar value moves with its own price, so the realized weight drifts
    away from the target (e.g. the winners' weight rises) rather than
    being silently re-targeted every day -- a prior version of this
    function fed the same constant target weight into
    :func:`backtest_weights` every day of the holding period, which is
    daily rebalancing to that target, not drift (see CHANGELOG.md's B21
    entry).

    A resampled label (e.g. a calendar month-end from ``"ME"``) may not
    itself be a trading day present in ``prices.index`` -- reindexing
    straight onto ``prices.index`` would then silently drop that target
    entirely, leaving the *previous* target in effect until the next
    label that happens to land on a trading day (also fixed in B21: the
    label is folded into the union of both indices before forward-filling,
    so it still carries onto the next actual trading day instead of being
    lost).

    Per-period returns come from ``prices.pct_change()``, so ``prices``
    must be a price panel (not already a returns panel) sharing
    ``target_weights``' columns. Turnover is reported only on an actual
    rebalance day (target vs. the drifted weight the prior segment ended
    at); the drift between rebalances is a passive value change, not a
    trade, so it never appears as turnover. A rebalance day is identified
    by *which scheduled target* is in effect, not by whether its weight
    values happen to differ from the previous day's -- a periodic
    schedule that reasserts numerically the same target (e.g. "rebalance
    monthly back to 60/40") is still a real trade if the position has
    since drifted away from it, not a no-op.
    """
    returns = prices.pct_change().fillna(0.0)

    rebalance_points = target_weights.resample(frequency).last().dropna(how="all")
    # An id per scheduled rebalance (not the weight values themselves) is
    # what identifies a rebalance day -- two consecutive schedule entries
    # can legitimately have identical target weights.
    rebalance_ids = pd.Series(
        range(len(rebalance_points)), index=rebalance_points.index, dtype=float
    )
    combined_index = prices.index.union(rebalance_points.index)
    aligned_ids = rebalance_ids.reindex(combined_index).ffill().reindex(prices.index).fillna(-1.0)
    aligned_targets = (
        rebalance_points.reindex(combined_index)
        .ffill()
        .reindex(prices.index)
        .reindex(columns=prices.columns)
        .fillna(0.0)
    )

    is_rebalance_day = aligned_ids.ne(aligned_ids.shift(1))
    is_rebalance_day.iloc[0] = True
    segment_id = is_rebalance_day.cumsum()

    growth = 1.0 + returns
    cum_growth = growth.groupby(segment_id).cumprod()
    # The weight actually held going into each day's return: the fresh
    # target on a rebalance day (cum_growth_prev == 1 there), or the
    # drifted continuation of the segment's target otherwise -- feeding
    # *this* (not the constant target) into backtest_weights is what
    # implements drift rather than daily re-rebalancing.
    cum_growth_prev = cum_growth.groupby(segment_id).shift(1).fillna(1.0)
    segment_target = aligned_targets.groupby(segment_id).transform("first")
    portfolio_value_prev = (segment_target * cum_growth_prev).sum(axis=1)
    drifted_weights = (
        segment_target.mul(cum_growth_prev)
        .div(portfolio_value_prev.replace(0.0, np.nan), axis=0)
        .fillna(0.0)
    )

    gross_returns = (drifted_weights * returns).sum(axis=1)

    # Turnover only at an actual rebalance: compare the new target against
    # the weight the *previous* segment drifted to by its last day, not a
    # naive day-over-day diff of drifted_weights (which would wrongly
    # count every day's passive drift as a trade).
    segment_end_growth = cum_growth.groupby(segment_id).transform("last")
    segment_end_value = (segment_target * segment_end_growth).sum(axis=1)
    segment_end_weight = (
        segment_end_growth.mul(segment_target)
        .div(segment_end_value.replace(0.0, np.nan), axis=0)
        .fillna(0.0)
    )
    prev_segment_end_weight = segment_end_weight.shift(1)
    turnover_at_rebalance = (aligned_targets - prev_segment_end_weight).abs().sum(axis=1) / 2.0
    turnover_series = turnover_at_rebalance.where(is_rebalance_day, 0.0)
    # The very first period has no prior position to diff against,
    # matching backtest_weights'/evaluation.performance.turnover's own
    # convention of treating it as 0 rather than a diff from an assumed
    # all-cash start.
    turnover_series.iloc[0] = 0.0

    if cost_model is not None:
        costs = cost_model(turnover_series)
        net_returns = gross_returns - costs
    else:
        net_returns = gross_returns
    nav = cumulative_nav(net_returns)

    return BacktestResult(
        gross_returns=gross_returns, net_returns=net_returns, nav=nav, turnover=turnover_series
    )
