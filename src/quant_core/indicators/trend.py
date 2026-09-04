"""Trend and directional indicators."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core.indicators.moving import ma
from quant_core.indicators.volatility import atr


def bias(close: pd.Series, *, window: int) -> pd.Series:
    """BIAS = (close - MA) / MA * 100."""
    ma_window = ma(close, window=window)
    return (close - ma_window) / ma_window.replace(0, np.nan) * 100


def roc(close: pd.Series, *, window: int = 12) -> pd.Series:
    """Rate of change, percent."""
    shifted = close.shift(window)
    with np.errstate(divide="ignore", invalid="ignore"):
        value = np.where(
            (shifted == 0) | np.isinf(shifted) | np.isinf(close),
            np.nan,
            (close - shifted) / shifted * 100,
        )
    return pd.Series(value, index=close.index)


def momentum(close: pd.Series, *, window: int = 10) -> pd.Series:
    """Price momentum: close - close.shift(window)."""
    return close - close.shift(window)


def sar(
    high: pd.Series,
    low: pd.Series,
    *,
    af_start: float = 0.02,
    af_increment: float = 0.02,
    af_max: float = 0.2,
) -> pd.Series:
    """Parabolic SAR. NaN entries are forward-filled before the recursion."""
    length = len(high)
    if length == 0:
        return pd.Series([], index=high.index, dtype=float)

    high_ffill = high.ffill()
    low_ffill = low.ffill()

    result = pd.Series(np.zeros(length), index=high.index)
    ep = high_ffill.iloc[0]
    af = af_start
    trend = 1
    result.iloc[0] = low_ffill.iloc[0]

    for i in range(1, length):
        result.iloc[i] = result.iloc[i - 1] + af * (ep - result.iloc[i - 1])
        sar_raw = result.iloc[i]

        if trend == 1:
            if low_ffill.iloc[i] < sar_raw:
                trend = -1
                result.iloc[i] = ep
                ep = low_ffill.iloc[i]
                af = af_start
            else:
                result.iloc[i] = min(sar_raw, low_ffill.iloc[i - 1], low_ffill.iloc[i])
                if high_ffill.iloc[i] > ep:
                    ep = high_ffill.iloc[i]
                    af = min(af + af_increment, af_max)
        elif high_ffill.iloc[i] > sar_raw:
            trend = 1
            result.iloc[i] = ep
            ep = high_ffill.iloc[i]
            af = af_start
        else:
            result.iloc[i] = max(sar_raw, high_ffill.iloc[i - 1], high_ffill.iloc[i])
            if low_ffill.iloc[i] < ep:
                ep = low_ffill.iloc[i]
                af = min(af + af_increment, af_max)

    return result


def adx(
    high: pd.Series, low: pd.Series, close: pd.Series, *, window: int = 14
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Average Directional Index. Returns (ADX, +DI, -DI)."""
    up_move = high - high.shift(1)
    down_move = low.shift(1) - low

    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0)

    tr_val = atr(high, low, close, window=1)

    smoothed_tr = tr_val.ewm(alpha=1 / window, adjust=False).mean()
    smoothed_plus_dm = plus_dm.ewm(alpha=1 / window, adjust=False).mean()
    smoothed_minus_dm = minus_dm.ewm(alpha=1 / window, adjust=False).mean()

    plus_di = pd.Series(
        np.where(smoothed_tr == 0, 0.0, 100 * smoothed_plus_dm / smoothed_tr),
        index=smoothed_tr.index,
    )
    minus_di = pd.Series(
        np.where(smoothed_tr == 0, 0.0, 100 * smoothed_minus_dm / smoothed_tr),
        index=smoothed_tr.index,
    )

    di_sum = plus_di + minus_di
    with np.errstate(invalid="ignore", divide="ignore"):
        dx_raw = 100 * (plus_di - minus_di).abs() / di_sum
    dx = dx_raw.where(di_sum != 0, 0.0)
    adx_val = ma(dx, window=window)
    adx_val.iloc[:window] = np.nan

    return adx_val, plus_di, minus_di


def dmi(
    high: pd.Series, low: pd.Series, close: pd.Series, *, window: int = 14
) -> tuple[pd.Series, pd.Series]:
    """+DI and -DI only (thin wrapper over :func:`adx`)."""
    _, plus_di, minus_di = adx(high, low, close, window=window)
    return plus_di, minus_di


def ma_multi_align(close: pd.Series, *, windows: tuple[int, ...] = (5, 10, 20, 60)) -> pd.Series:
    """Multi-MA alignment score: product of (ma_short > ma_long) across
    consecutive window pairs. 1.0 = fully bullish-aligned."""
    mas = {w: ma(close, window=w) for w in windows}
    align = pd.Series(1.0, index=close.index)
    for i in range(len(windows) - 1):
        w_short, w_long = windows[i], windows[i + 1]
        align = align * (mas[w_short] > mas[w_long]).astype(float)
    return align
