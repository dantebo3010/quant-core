"""Benchmark-relative statistics: alpha/beta, information ratio, capture
ratios, Treynor ratio, rolling beta, relative drawdown, Ulcer Index,
recovery time, tail ratio, downside deviation.

Ports analysis_v2/backtesting/risk_benchmark.py,
analysis_v2/backtesting/risk_drawdown.py (Ulcer Index, recovery time) and
analysis_v2/backtesting/risk_volatility.py (tail ratio, downside deviation).
See docs/migration/inventory.md section 3, B12.

``periods_per_year`` never has a default (docs/versioning.md section 7).
``min_observations`` never has a default: the source hardcoded 10 for
``calculate_alpha_beta`` with no rationale given for that specific value --
callers must decide it explicitly rather than inherit an unexplained
constant.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core._validate import (
    require_finite,
    require_no_inf,
    require_positive,
    require_positive_integer,
    require_series,
)


def _as_returns(benchmark_returns: pd.Series) -> pd.Series:
    """Guard against price-level data being passed instead of returns.

    Price-level data has values >> 1 (e.g. 4343.88 for an index level);
    return data is typically in [-1, 1]. Matches
    risk_benchmark.py's ``abs(benchmark_returns.iloc[0]) > 2`` guard,
    which protects against a documented historical bug where alpha=-1.0
    resulted from accidentally passing price levels instead of returns.
    """
    if len(benchmark_returns) > 0 and abs(benchmark_returns.iloc[0]) > 2:
        return benchmark_returns.pct_change(fill_method=None).dropna()
    return benchmark_returns


def alpha_beta(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    *,
    periods_per_year: float,
    min_observations: int,
    risk_free: float = 0.03,
) -> tuple[float, float]:
    """OLS-implied annualized alpha and beta vs. a benchmark.

    Returns ``(alpha, beta)`` where alpha is annualized. ``(0.0, 0.0)`` if
    fewer than ``min_observations`` common, non-NaN observations remain
    after aligning the two series (matches
    risk_benchmark.py::calculate_alpha_beta).
    """
    require_series(strategy_returns, "strategy_returns")
    require_series(benchmark_returns, "benchmark_returns")
    require_no_inf(strategy_returns.to_numpy(), "alpha_beta: strategy_returns")
    require_no_inf(benchmark_returns.to_numpy(), "alpha_beta: benchmark_returns")
    require_positive(periods_per_year, "alpha_beta: periods_per_year")
    require_positive_integer(min_observations, "alpha_beta: min_observations")
    require_finite(risk_free, "alpha_beta: risk_free")
    benchmark_returns = _as_returns(benchmark_returns)
    if benchmark_returns.empty:
        return 0.0, 0.0
    common = strategy_returns.dropna().align(benchmark_returns.dropna(), join="inner")
    if len(common[0]) < min_observations:
        return 0.0, 0.0
    y = common[0].to_numpy()
    x = common[1].to_numpy()
    daily_rf = risk_free / periods_per_year
    y_excess = y - daily_rf
    x_excess = x - daily_rf
    x_centered = x_excess - np.mean(x_excess)
    y_centered = y_excess - np.mean(y_excess)
    var_x = float(np.mean(x_centered**2))
    covariance = float(np.mean(x_centered * y_centered))
    beta = covariance / var_x if var_x > 1e-24 else 0.0
    alpha_daily = float(np.mean(y_excess) - beta * np.mean(x_excess))
    alpha_annual = (1.0 + alpha_daily) ** periods_per_year - 1.0
    return alpha_annual, beta


def legacy_alpha_beta(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    *,
    periods_per_year: float,
    min_observations: int,
    risk_free: float = 0.03,
) -> tuple[float, float]:
    """Reproduce the source's mixed-ddof alpha/beta calculation.

    The source divides a sample covariance (``n-1`` denominator) by a
    population variance (``n`` denominator), inflating beta by ``n/(n-1)``.
    This function is retained for historical result reproduction only.
    """
    require_series(strategy_returns, "strategy_returns")
    require_series(benchmark_returns, "benchmark_returns")
    require_no_inf(strategy_returns.to_numpy(), "legacy_alpha_beta: strategy_returns")
    require_no_inf(benchmark_returns.to_numpy(), "legacy_alpha_beta: benchmark_returns")
    require_positive(periods_per_year, "legacy_alpha_beta: periods_per_year")
    require_positive_integer(min_observations, "legacy_alpha_beta: min_observations")
    require_finite(risk_free, "legacy_alpha_beta: risk_free")
    benchmark_returns = _as_returns(benchmark_returns)
    common = strategy_returns.dropna().align(benchmark_returns.dropna(), join="inner")
    if len(common[0]) < min_observations:
        return 0.0, 0.0
    y = common[0].to_numpy()
    x = common[1].to_numpy()
    daily_rf = risk_free / periods_per_year
    y_excess = y - daily_rf
    x_excess = x - daily_rf
    var_x = np.var(x_excess)
    beta = float(np.cov(x_excess, y_excess)[0, 1] / var_x) if var_x > 0 else 0.0
    alpha_daily = float(np.mean(y_excess) - beta * np.mean(x_excess))
    return (1.0 + alpha_daily) ** periods_per_year - 1.0, beta


def information_ratio(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    *,
    periods_per_year: float,
) -> tuple[float, float]:
    """Information ratio and tracking error vs. a benchmark.

    Returns ``(information_ratio, tracking_error)``. Matches
    risk_benchmark.py::calculate_information_ratio.
    """
    require_series(strategy_returns, "strategy_returns")
    require_series(benchmark_returns, "benchmark_returns")
    require_no_inf(strategy_returns.to_numpy(), "information_ratio: strategy_returns")
    require_no_inf(benchmark_returns.to_numpy(), "information_ratio: benchmark_returns")
    require_positive(periods_per_year, "information_ratio: periods_per_year")
    benchmark_returns = _as_returns(benchmark_returns)
    common = strategy_returns.dropna().align(benchmark_returns.dropna(), join="inner")
    if len(common[0]) < 2:
        return 0.0, 0.0
    excess = common[0] - common[1]
    tracking_error = float(excess.std() * np.sqrt(periods_per_year))
    if tracking_error > 0:
        annual_excess = float(excess.mean() * periods_per_year)
        ir = annual_excess / tracking_error
    else:
        ir = 0.0
    return ir, tracking_error


def capture_ratios(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
) -> tuple[float, float]:
    """Up-capture and down-capture ratios vs. a benchmark.

    Down-capture preserves the sign of strategy returns. A strategy that
    gains while the benchmark falls therefore has negative down-capture,
    which correctly represents downside protection. Up-capture matches
    ``risk_benchmark.py::calculate_capture_ratios`` exactly; down-capture
    is a deliberate correction of that source's ``abs()``-on-both-sides
    formula (see :func:`legacy_capture_ratios` for the original, retained
    for historical result reproduction).
    """
    require_series(strategy_returns, "strategy_returns")
    require_series(benchmark_returns, "benchmark_returns")
    common = strategy_returns.dropna().align(benchmark_returns.dropna(), join="inner")
    if len(common[0]) < 2:
        return 0.0, 0.0
    strat, bench = common[0], common[1]
    up_mask = bench > 0
    down_mask = bench < 0
    up_sum = bench[up_mask].sum()
    up_capture = float(strat[up_mask].sum() / up_sum) if up_sum != 0 else 0.0
    bench_down_sum = bench[down_mask].sum()
    if abs(bench_down_sum) > 1e-10:
        down_capture = float(strat[down_mask].sum() / bench_down_sum)
    else:
        down_capture = 0.0
    return up_capture, down_capture


def legacy_capture_ratios(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
) -> tuple[float, float]:
    """Reproduce the source's down-capture formula exactly.

    The source takes ``abs()`` of both the numerator and denominator sums
    on down days, which discards the sign of the strategy's own returns:
    a strategy that *gains* on days the benchmark falls gets a positive
    (rather than the correct negative) down-capture, silently reading as
    downside participation instead of downside protection. This function
    is retained for historical result reproduction only -- see
    :func:`capture_ratios` for the corrected, sign-preserving formula.
    """
    require_series(strategy_returns, "strategy_returns")
    require_series(benchmark_returns, "benchmark_returns")
    common = strategy_returns.dropna().align(benchmark_returns.dropna(), join="inner")
    if len(common[0]) < 2:
        return 0.0, 0.0
    strat, bench = common[0], common[1]
    up_mask = bench > 0
    down_mask = bench < 0
    up_sum = bench[up_mask].sum()
    up_capture = float(strat[up_mask].sum() / up_sum) if up_sum != 0 else 0.0
    bench_down_abs_sum = abs(bench[down_mask]).sum()
    if bench_down_abs_sum > 1e-10:
        down_capture = float(abs(strat[down_mask]).sum() / bench_down_abs_sum)
    else:
        down_capture = 0.0
    return up_capture, down_capture


def treynor_ratio(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    *,
    periods_per_year: float,
    min_observations: int,
    risk_free: float = 0.03,
) -> float:
    """Treynor ratio: (annualized return - risk-free rate) / beta.

    0.0 if beta <= 0 (an unhedgeable or undefined ratio). Beta uses the
    statistically consistent OLS convention implemented by :func:`alpha_beta`.
    """
    require_series(strategy_returns, "strategy_returns")
    require_positive(periods_per_year, "treynor_ratio: periods_per_year")
    require_positive_integer(min_observations, "treynor_ratio: min_observations")
    require_finite(risk_free, "treynor_ratio: risk_free")
    _, beta = alpha_beta(
        strategy_returns,
        benchmark_returns,
        periods_per_year=periods_per_year,
        min_observations=min_observations,
        risk_free=risk_free,
    )
    if beta <= 0:
        return 0.0
    valid = strategy_returns.dropna()
    annual_return = float((1.0 + valid).prod() ** (periods_per_year / len(valid)) - 1.0)
    return (annual_return - risk_free) / beta


def legacy_treynor_ratio(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    *,
    periods_per_year: float,
    min_observations: int,
    risk_free: float = 0.03,
) -> float:
    """Reproduce the source Treynor ratio using its mixed-ddof beta.

    Retained only for historical result reproduction. New calculations should
    use :func:`treynor_ratio`.
    """
    require_series(strategy_returns, "strategy_returns")
    require_positive(periods_per_year, "legacy_treynor_ratio: periods_per_year")
    require_positive_integer(min_observations, "legacy_treynor_ratio: min_observations")
    require_finite(risk_free, "legacy_treynor_ratio: risk_free")
    _, beta = legacy_alpha_beta(
        strategy_returns,
        benchmark_returns,
        periods_per_year=periods_per_year,
        min_observations=min_observations,
        risk_free=risk_free,
    )
    if beta <= 0:
        return 0.0
    valid = strategy_returns.dropna()
    annual_return = float((1.0 + valid).prod() ** (periods_per_year / len(valid)) - 1.0)
    return (annual_return - risk_free) / beta


def rolling_beta(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    *,
    window: int = 60,
) -> pd.Series:
    """Rolling-window beta estimate.

    NaN for windows with insufficient data or zero benchmark variance
    (``+/-inf`` results from a zero-variance window are also mapped to
    NaN). Matches risk_benchmark.py::calculate_rolling_beta.
    """
    require_series(strategy_returns, "strategy_returns")
    require_series(benchmark_returns, "benchmark_returns")
    common = strategy_returns.dropna().align(benchmark_returns.dropna(), join="inner")
    if len(common[0]) < window:
        return pd.Series(dtype=float)
    strat, bench = common[0], common[1]
    rolling_cov = strat.rolling(window).cov(bench)
    rolling_var = bench.rolling(window).var()
    beta = rolling_cov / rolling_var
    return beta.replace([np.inf, -np.inf], np.nan)


def relative_drawdown(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
) -> float:
    """Maximum drawdown of the cumulative excess-return series (strategy
    minus benchmark, compounded). Matches
    risk_benchmark.py::calculate_relative_drawdown.
    """
    require_series(strategy_returns, "strategy_returns")
    require_series(benchmark_returns, "benchmark_returns")
    common = strategy_returns.dropna().align(benchmark_returns.dropna(), join="inner")
    if len(common[0]) < 2:
        return 0.0
    excess_cum = (1.0 + common[0] - common[1]).cumprod()
    peak = excess_cum.cummax()
    dd = (peak - excess_cum) / peak
    return float(dd.max())


def _drawdown_from_prices(prices: pd.Series) -> pd.Series:
    if prices.empty:
        return pd.Series(dtype=float)
    cummax = prices.cummax()
    with np.errstate(divide="ignore", invalid="ignore"):
        dd = (cummax - prices) / cummax
    return dd.where(cummax != 0, np.nan)


def ulcer_index(prices: pd.Series, *, window: int = 14) -> float:
    """Ulcer Index: root-mean-square drawdown over the trailing ``window``,
    evaluated at the series' last observation. Matches
    risk_drawdown.py::calculate_ulcer_index.
    """
    require_series(prices, "prices")
    if prices.empty or len(prices) < 2:
        return 0.0
    dd_sq = _drawdown_from_prices(prices) ** 2
    w = min(window, len(dd_sq))
    mean_sq = dd_sq.rolling(w).mean().dropna()
    if mean_sq.empty:
        return 0.0
    return float(np.sqrt(mean_sq.iloc[-1]))


def recovery_time(prices: pd.Series) -> dict:
    """Drawdown recovery-time analysis: max and current recovery length
    (in calendar days for a ``DatetimeIndex``, else index-unit steps), and
    whether the series is currently in a drawdown (> 0.1%). Matches
    risk_drawdown.py::compute_recovery_time.
    """
    require_series(prices, "prices")
    if len(prices) == 0:
        return {"max_recovery_days": 0, "current_recovery_days": 0, "in_drawdown": False}

    dd = _drawdown_from_prices(prices)
    cummax = prices.cummax()
    in_drawdown = bool(dd.iloc[-1] > 0.001)

    if in_drawdown:
        last_high_idx = prices[prices == cummax.iloc[-1]].index[0]
        if isinstance(prices.index, pd.DatetimeIndex):
            current_recovery = (prices.index[-1] - last_high_idx).days
        else:
            current_recovery = int(prices.index[-1] - last_high_idx)
    else:
        current_recovery = 0

    in_dd = False
    dd_start = None
    max_recovery = 0
    for i in range(len(prices)):
        if dd.iloc[i] > 0.001 and not in_dd:
            in_dd = True
            dd_start = cummax.iloc[: i + 1].idxmax()
        elif dd.iloc[i] < 0.001 and in_dd:
            in_dd = False
            if dd_start is not None:
                if isinstance(prices.index, pd.DatetimeIndex):
                    recovery_days = (prices.index[i] - dd_start).days
                else:
                    recovery_days = int(prices.index[i] - dd_start)
                max_recovery = max(max_recovery, recovery_days)
                dd_start = None

    if in_dd and dd_start is not None:
        if isinstance(prices.index, pd.DatetimeIndex):
            recovery_days = (prices.index[-1] - dd_start).days
        else:
            recovery_days = int(prices.index[-1] - dd_start)
        max_recovery = max(max_recovery, recovery_days)

    return {
        "max_recovery_days": max_recovery,
        "current_recovery_days": current_recovery if in_drawdown else 0,
        "in_drawdown": in_drawdown,
    }


def tail_ratio(
    returns: pd.Series,
    *,
    lower_percentile: float = 5.0,
    upper_percentile: float = 95.0,
) -> float:
    """Tail ratio: ``upper_percentile / abs(lower_percentile)``.

    > 1 means the upside tail is fatter, < 1 means the downside tail is
    fatter, 1.0 (the fallback) means symmetric or too few observations
    (< 20). Matches risk_volatility.py::calculate_tail_ratio.
    """
    require_series(returns, "returns")
    valid = returns.dropna()
    if len(valid) < 20:
        return 1.0
    upper = float(valid.quantile(upper_percentile / 100.0))
    lower = float(valid.quantile(lower_percentile / 100.0))
    if abs(lower) == 0:
        return 1.0
    return upper / abs(lower)


def downside_deviation(
    returns: pd.Series,
    *,
    periods_per_year: float,
    threshold: float = 0.0,
) -> float:
    """Annualized standard deviation of returns below ``threshold``.

    0.0 if fewer than 2 observations or no returns fall below the
    threshold. Matches risk_volatility.py::calculate_downside_deviation.
    """
    require_series(returns, "returns")
    valid = returns.dropna()
    if len(valid) < 2:
        return 0.0
    downside = valid[valid < threshold]
    if len(downside) == 0:
        return 0.0
    return float(downside.std() * np.sqrt(periods_per_year))
