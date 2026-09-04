"""Bounded oscillators: RSI, KDJ, WR, CCI, MACD."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core._validate import require_series
from quant_core.indicators.moving import ema


def macd(
    close: pd.Series, *, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """MACD. Returns (dif, dea, histogram) where histogram = (dif - dea) * 2."""
    require_series(close)
    if len(close) < slow:
        nan_series = pd.Series(np.nan, index=close.index)
        return nan_series, nan_series, nan_series
    ema_fast = ema(close, span=fast)
    ema_slow = ema(close, span=slow)
    dif = ema_fast - ema_slow
    dea = ema(dif, span=signal)
    hist = (dif - dea) * 2
    return dif, dea, hist


def rsi(close: pd.Series, *, window: int = 14) -> pd.Series:
    """Relative Strength Index in [0, 100].

    gain == loss == 0 (flat) -> NaN; gain > 0, loss == 0 -> 100.
    """
    require_series(close)
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window=window).mean()
    loss = (-delta.clip(upper=0)).rolling(window=window).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        value = np.where(
            loss == 0,
            np.where(gain == 0, np.nan, 100.0),
            100 - (100 / (1 + gain / loss)),
        )
    return pd.Series(value, index=close.index)


def kdj(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    *,
    n: int = 9,
    m1: int = 3,
    m2: int = 3,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Stochastic KDJ. Returns (K, D, J)."""
    low_n = low.rolling(window=n).min()
    high_n = high.rolling(window=n).max()
    denom = high_n - low_n
    rsv = pd.Series(
        np.where(denom == 0, np.nan, (close - low_n) / denom * 100), index=close.index
    )
    k = rsv.ewm(alpha=1 / m1, adjust=False).mean()
    d = k.ewm(alpha=1 / m2, adjust=False).mean()
    j = 3 * k - 2 * d
    return k, d, j


def wr(high: pd.Series, low: pd.Series, close: pd.Series, *, window: int = 14) -> pd.Series:
    """Williams %R in [-100, 0]."""
    high_n = high.rolling(window=window).max()
    low_n = low.rolling(window=window).min()
    denom = high_n - low_n
    with np.errstate(divide="ignore", invalid="ignore"):
        value = np.where(denom == 0, np.nan, (high_n - close) / denom * -100)
    return pd.Series(value, index=close.index)


def cci(high: pd.Series, low: pd.Series, close: pd.Series, *, window: int = 14) -> pd.Series:
    """Commodity Channel Index."""
    tp = (high + low + close) / 3
    ma_tp = tp.rolling(window=window).mean()
    md = tp.rolling(window=window).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (tp - ma_tp) / (0.015 * md.replace(0, np.nan))
