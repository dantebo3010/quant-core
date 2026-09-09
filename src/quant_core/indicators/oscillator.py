"""Bounded oscillators: RSI, KDJ, WR, CCI, MACD."""

from __future__ import annotations

import numpy as np

from quant_core._panel import full_like, wrap_like
from quant_core._typing import Panel
from quant_core._validate import require_aligned, require_series_or_dataframe
from quant_core.indicators.moving import ema


def macd(
    close: Panel, *, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[Panel, Panel, Panel]:
    """MACD. Returns (dif, dea, histogram) where histogram = (dif - dea) * 2."""
    require_series_or_dataframe(close)
    if len(close) < slow:
        nan_panel = full_like(close, np.nan)
        return nan_panel, nan_panel, nan_panel
    ema_fast = ema(close, span=fast)
    ema_slow = ema(close, span=slow)
    dif = ema_fast - ema_slow
    dea = ema(dif, span=signal)
    hist = (dif - dea) * 2
    return dif, dea, hist


def rsi(close: Panel, *, window: int = 14) -> Panel:
    """Relative Strength Index in [0, 100].

    gain == loss == 0 (flat) -> NaN; gain > 0, loss == 0 -> 100.
    """
    require_series_or_dataframe(close)
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window=window).mean()
    loss = (-delta.clip(upper=0)).rolling(window=window).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        value = np.where(
            loss == 0,
            np.where(gain == 0, np.nan, 100.0),
            100 - (100 / (1 + gain / loss)),
        )
    return wrap_like(value, close)


def kdj(
    high: Panel,
    low: Panel,
    close: Panel,
    *,
    n: int = 9,
    m1: int = 3,
    m2: int = 3,
) -> tuple[Panel, Panel, Panel]:
    """Stochastic KDJ. Returns (K, D, J)."""
    require_aligned(high, low, close, names=("high", "low", "close"))
    low_n = low.rolling(window=n).min()
    high_n = high.rolling(window=n).max()
    denom = high_n - low_n
    rsv = wrap_like(np.where(denom == 0, np.nan, (close - low_n) / denom * 100), close)
    k = rsv.ewm(alpha=1 / m1, adjust=False).mean()
    d = k.ewm(alpha=1 / m2, adjust=False).mean()
    j = 3 * k - 2 * d
    return k, d, j


def wr(high: Panel, low: Panel, close: Panel, *, window: int = 14) -> Panel:
    """Williams %R in [-100, 0]."""
    require_aligned(high, low, close, names=("high", "low", "close"))
    high_n = high.rolling(window=window).max()
    low_n = low.rolling(window=window).min()
    denom = high_n - low_n
    with np.errstate(divide="ignore", invalid="ignore"):
        value = np.where(denom == 0, np.nan, (high_n - close) / denom * -100)
    return wrap_like(value, close)


def cci(high: Panel, low: Panel, close: Panel, *, window: int = 14) -> Panel:
    """Commodity Channel Index."""
    require_aligned(high, low, close, names=("high", "low", "close"))
    tp = (high + low + close) / 3
    ma_tp = tp.rolling(window=window).mean()
    md = tp.rolling(window=window).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (tp - ma_tp) / (0.015 * md.replace(0, np.nan))
