"""Factor construction primitives over wide (date x symbol) panels.

See docs/domains/03-factors.md's "因子构造原语" candidate list and
docs/migration/factor-core-plan.md batch F2. Axis-polymorphic like
quant_core.indicators (decision D1): every function here accepts a single
series or a wide panel with column-independent semantics.
"""

from __future__ import annotations

import numpy as np

from quant_core._panel import reduce_any, wrap_like
from quant_core._typing import Panel, ZeroDenominatorPolicy
from quant_core._validate import require_aligned


def momentum(close: Panel, *, window: int, skip: int = 0) -> Panel:
    """N-period return factor, optionally skipping the most recent
    ``skip`` periods -- the academic "12-1" convention (e.g. Jegadeesh-
    Titman): skip the most recent month to avoid the short-term reversal
    effect overlapping with the momentum signal.

    ``momentum(close, window=window, skip=0)`` (the default) matches
    ``quant_lab.momentum.momentum(close, window)`` in analysis_v2, i.e.
    ``close.pct_change(window)`` -- with one deliberate divergence: a zero
    price ``window`` bars ago produces NaN here, not ``pct_change``'s
    ``inf``. A literal zero close is not a valid price for any of the
    other functions in this module either, so NaN (this module's uniform
    "not a valid ratio" signal, see :func:`value_ratio`) was chosen over
    reproducing an infinity that nothing downstream can use. This never
    fires on real price data, only on the degenerate zero-price case.

    Parameters
    ----------
    close : pd.Series | pd.DataFrame
    window : int
        Lookback length, >= 1.
    skip : int
        Bars to skip most recently, >= 0. Default 0 is a plain N-period
        return: ``close / close.shift(window) - 1``. skip=21, window=231
        is the common "12-1 month" convention on daily bars.

    Returns
    -------
    pd.Series | pd.DataFrame
        Same shape as ``close``. First ``window + skip`` values are NaN.
    """
    if window < 1:
        raise ValueError(f"momentum: window must be >= 1, got {window}")
    if skip < 0:
        raise ValueError(f"momentum: skip must be >= 0, got {skip}")
    recent = close.shift(skip)
    past = close.shift(window + skip)
    return recent / past.replace(0, np.nan) - 1


def reversal(close: Panel, *, window: int) -> Panel:
    """Short-term reversal factor: the negative of an N-period return, so
    that a high value means "recently fell, expected to bounce back".

    Matches ``quant_lab.momentum.reversal(close, window)`` in analysis_v2
    (``-close.pct_change(window)``); shares :func:`momentum`'s zero-price
    divergence.
    """
    return -momentum(close, window=window)


def realized_volatility(
    returns: Panel, *, window: int, ddof: int, periods_per_year: float | None
) -> Panel:
    """Rolling standard deviation of returns, optionally annualized.

    Parameters
    ----------
    returns : pd.Series | pd.DataFrame
        Simple (or log) returns, already computed by the caller -- this
        function does not derive returns from a price series itself (see
        ``quant_core.indicators`` for that, or feed it
        ``close.pct_change()``).
    window : int
        Rolling window, >= 1. Strict warm-up: ``min_periods=window``.
    ddof : int
        Delta degrees of freedom for the standard deviation. No default:
        ``quant_lab.volatility.volatility`` (analysis_v2) uses pandas'
        default ``ddof=1``, but conventions vary -- pass it explicitly.
    periods_per_year : float | None
        Multiply the result by ``sqrt(periods_per_year)`` to annualize;
        None for the unannualized per-period estimate. The analysis_v2
        source this is ported from never annualizes this particular
        factor (``periods_per_year=None`` reproduces it exactly).

    Returns
    -------
    pd.Series | pd.DataFrame
        Same shape as ``returns``. First ``window - 1`` values are NaN.
    """
    if window < 1:
        raise ValueError(f"realized_volatility: window must be >= 1, got {window}")
    result = returns.rolling(window=window, min_periods=window).std(ddof=ddof)
    if periods_per_year is not None:
        result = result * np.sqrt(periods_per_year)
    return result


def amihud_illiquidity(returns: Panel, turnover_value: Panel, *, window: int) -> Panel:
    """Amihud (2002) illiquidity: rolling mean of |return| / dollar
    turnover.

    Parameters
    ----------
    returns : pd.Series | pd.DataFrame
        Simple returns, already computed by the caller.
    turnover_value : pd.Series | pd.DataFrame
        Same-bar dollar (or yuan) trading value. Zero is treated as
        missing (NaN), not a literal zero-liquidity reading.
    window : int
        Rolling window, >= 1.

    Returns
    -------
    pd.Series | pd.DataFrame
        Same shape as ``returns``, scaled by 1e9 -- matches
        ``quant_lab.volatility.amihud_illiquidity`` (analysis_v2), whose
        scale keeps values in a convenient range for a CNY-denominated
        ``amount`` in yuan rather than the raw (astronomically small)
        ratio.
    """
    require_aligned(returns, turnover_value, names=("returns", "turnover_value"))
    if window < 1:
        raise ValueError(f"amihud_illiquidity: window must be >= 1, got {window}")
    ratio = returns.abs() / turnover_value.replace(0, np.nan) * 1e9
    return ratio.rolling(window=window).mean()


def value_ratio(
    numerator: Panel, denominator: Panel, *, zero_denominator: ZeroDenominatorPolicy = "nan"
) -> Panel:
    """``numerator / denominator``, with an explicit zero-denominator
    policy -- the shared shape for value factors like earnings yield
    (earnings / price) or book-to-market (book value / market cap), which
    disagree in practice on what a zero or negative denominator means.

    No implicit default across libraries exists for this (unlike, say,
    ``ddof``, where pandas' own default is a reasonable anchor) -- see
    :func:`quant_core.factors.cross_section.cross_zscore`'s
    ``zero_variance`` parameter for the same shaped decision on a
    different axis, reusing the same three-way policy type.

    Parameters
    ----------
    numerator, denominator : pd.Series | pd.DataFrame
    zero_denominator : {"nan", "zero", "raise"}
        "nan" (default): division by zero produces NaN.
        "zero": division by zero produces 0.0.
        "raise": division by zero raises ValueError.

    Returns
    -------
    pd.Series | pd.DataFrame
        Same shape as ``numerator``.
    """
    require_aligned(numerator, denominator, names=("numerator", "denominator"))
    if zero_denominator == "raise":
        if reduce_any(denominator == 0):
            msg = "value_ratio: denominator contains zero and zero_denominator='raise'"
            raise ValueError(msg)
        return numerator / denominator
    if zero_denominator == "zero":
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(denominator == 0, 0.0, numerator / denominator)
        return wrap_like(result, numerator)
    if zero_denominator == "nan":
        return numerator / denominator.replace(0, np.nan)
    raise ValueError(f"value_ratio: unknown zero_denominator policy {zero_denominator!r}")
