"""Moving averages.

Copied from analysis_v2/analysis_v2/indicators/indicators.py (zero internal
dependencies in the source) with signatures made keyword-only past the
primary series argument, per docs/api-design.md.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core._validate import require_series


def ma(series: pd.Series, *, window: int) -> pd.Series:
    """Simple moving average.

    Parameters
    ----------
    series : pd.Series
    window : int
        Rolling window size, >= 1.

    Returns
    -------
    pd.Series
        Same index as ``series``. First ``window - 1`` values are NaN.
    """
    require_series(series)
    if window < 1:
        raise ValueError(f"ma: window must be >= 1, got {window}")
    return series.rolling(window=window).mean()


def sma(series: pd.Series, *, window: int) -> pd.Series:
    """Alias for :func:`ma`."""
    return ma(series, window=window)


def ema(series: pd.Series, *, span: int) -> pd.Series:
    """Exponential moving average (``adjust=False``, i.e. the recursive form).

    Parameters
    ----------
    series : pd.Series
    span : int
        EMA span, >= 1. alpha = 2 / (span + 1).
    """
    require_series(series)
    if span < 1:
        raise ValueError(f"ema: span must be >= 1, got {span}")
    return series.ewm(span=span, adjust=False).mean()


def wma(series: pd.Series, *, window: int) -> pd.Series:
    """Linearly weighted moving average (most recent value weighted highest)."""
    require_series(series)
    if window < 1:
        raise ValueError(f"wma: window must be >= 1, got {window}")
    clean = series.replace([np.inf, -np.inf], np.nan)
    weights = np.arange(1, window + 1)
    return clean.rolling(window=window).apply(
        lambda x: np.dot(x, weights) / weights.sum(), raw=True
    )


def kama(close: pd.Series, *, window: int = 20) -> pd.Series:
    """Kaufman's Adaptive Moving Average.

    Parameters
    ----------
    close : pd.Series
    window : int
        Efficiency-ratio lookback window, default 20.
    """
    require_series(close, "close")
    c = close.to_numpy(dtype=float)
    n = len(c)
    if n < window:
        return pd.Series(np.nan, index=close.index)
    change = np.abs(c[window:] - c[: n - window])
    abs_diff = np.abs(np.diff(c, prepend=c[0]))
    volatility = np.cumsum(abs_diff)
    vol_diff = volatility[window:] - volatility[: n - window]
    er = change / (vol_diff + 1e-12)
    fast_sc = 2.0 / 3.0
    slow_sc = 2.0 / 31.0
    smoothing = er * (fast_sc - slow_sc) + slow_sc
    smoothing_sq = smoothing * smoothing
    kama_arr = np.full(n, np.nan)
    kama_arr[window - 1] = c[window - 1]
    for i in range(window, n):
        kama_arr[i] = kama_arr[i - 1] + smoothing_sq[i - window] * (c[i] - kama_arr[i - 1])
    return pd.Series(kama_arr, index=close.index)
