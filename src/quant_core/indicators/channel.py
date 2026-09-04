"""Channel / range / position indicators."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core.indicators.moving import ma


def highest(series: pd.Series, *, window: int) -> pd.Series:
    """Rolling maximum."""
    if window < 1:
        raise ValueError(f"highest: window must be >= 1, got {window}")
    return series.rolling(window=window).max()


def lowest(series: pd.Series, *, window: int) -> pd.Series:
    """Rolling minimum."""
    if window < 1:
        raise ValueError(f"lowest: window must be >= 1, got {window}")
    return series.rolling(window=window).min()


def hhv(high: pd.Series, *, window: int) -> pd.Series:
    """Highest High Value (alias of :func:`highest` for a high-price series)."""
    return highest(high, window=window)


def llv(low: pd.Series, *, window: int) -> pd.Series:
    """Lowest Low Value (alias of :func:`lowest` for a low-price series)."""
    return lowest(low, window=window)


def boll(
    close: pd.Series, *, window: int = 20, num_std: float = 2.0
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Bollinger Bands. Returns (upper, mid, lower)."""
    mid = ma(close, window=window)
    std = close.rolling(window=window).std()
    upper = mid + num_std * std
    lower = mid - num_std * std
    return upper, mid, lower


def boll_width(
    close: pd.Series, *, window: int = 20, num_std: float = 2.0, relative: bool = False
) -> pd.Series:
    """Bollinger Band width. relative=True gives (upper-lower)/mid."""
    upper, mid, lower = boll(close, window=window, num_std=num_std)
    width = upper - lower
    if relative:
        width = width / mid.replace(0, np.nan)
    return width


def percentile_rank(close: pd.Series, *, window: int = 20) -> pd.Series:
    """Percentile rank of the latest value within its trailing window, in
    [0, 100]."""

    def _pr(x: np.ndarray) -> float:
        if len(x) < 2:
            return np.nan
        x_clean = x[~np.isnan(x)]
        if len(x_clean) < 2:
            return np.nan
        return (x_clean[:-1] <= x_clean[-1]).sum() / (len(x_clean) - 1) * 100

    return close.rolling(window, min_periods=1).apply(_pr, raw=True)


def distance_to_high(close: pd.Series, *, window: int = 20) -> pd.Series:
    """(rolling_high - close) / rolling_high."""
    rolling_high = close.rolling(window, min_periods=1).max()
    return (rolling_high - close) / rolling_high.replace(0, np.nan)


def distance_to_low(close: pd.Series, *, window: int = 20) -> pd.Series:
    """(close - rolling_low) / rolling_low."""
    rolling_low = close.rolling(window, min_periods=1).min()
    return (close - rolling_low) / rolling_low.replace(0, np.nan)


def breakout_strength(close: pd.Series, *, window: int = 20) -> pd.Series:
    """close / highest(close.shift(1), window - 1)."""
    if window < 2:
        raise ValueError(f"breakout_strength: window must be >= 2, got {window}")
    rolling_high = close.shift(1).rolling(window - 1, min_periods=1).max()
    return close / rolling_high.replace(0, np.nan)
