"""Volume-based indicators."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core.indicators.moving import ma


def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """On-Balance Volume: cumulative signed volume."""
    if close.isna().all() or volume.isna().all():
        return pd.Series(np.nan, index=close.index)
    if (volume < 0).any():
        raise ValueError("obv: volume contains negative values")
    direction = np.sign(close.diff())
    direction.iloc[0] = 0 if pd.notna(close.iloc[0]) else np.nan
    return (volume * direction).cumsum()


def vwma(close: pd.Series, volume: pd.Series, *, window: int = 20) -> pd.Series:
    """Volume-Weighted Moving Average."""
    pv = close * volume
    pv_sum = pv.rolling(window=window).sum()
    vol_sum = volume.rolling(window=window).sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        value = np.where(vol_sum == 0, np.nan, pv_sum / vol_sum)
    return pd.Series(value, index=close.index)


def mfi(
    high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, *, window: int = 14
) -> pd.Series:
    """Money Flow Index in [0, 100]."""
    if high.isna().all() or low.isna().all() or close.isna().all() or volume.isna().all():
        return pd.Series(np.nan, index=close.index)

    tp = (high + low + close) / 3
    mf = tp * volume
    tp_prev = tp.shift(1)
    unknown = tp.isna() | tp_prev.isna()
    positive_mf = mf.where((tp > tp_prev) & ~unknown, 0).rolling(window=window).sum()
    negative_mf = mf.where((tp < tp_prev) & ~unknown, 0).rolling(window=window).sum()

    ratio = np.where(
        negative_mf == 0, np.where(positive_mf == 0, np.nan, np.inf), positive_mf / negative_mf
    )
    return pd.Series(100 - (100 / (1 + ratio)), index=close.index)


def cmf(
    high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, *, window: int = 20
) -> pd.Series:
    """Chaikin Money Flow."""
    hl = (high - low).replace(0, np.nan)
    mfm = (((close - low) - (high - close)) / hl).clip(-1.0, 1.0)
    mfv = mfm * volume
    vol_sum = volume.rolling(window=window).sum().replace(0, np.nan)
    return mfv.rolling(window=window).sum() / vol_sum


def force_index(close: pd.Series, volume: pd.Series) -> pd.Series:
    """Force Index: (close - close.shift(1)) * volume."""
    if (volume < 0).any():
        raise ValueError("force_index: volume contains negative values")
    if close.isna().all() or volume.isna().all():
        return pd.Series(np.nan, index=close.index)
    diff = (close - close.shift(1)).replace([np.inf, -np.inf], np.nan)
    return (diff * volume).fillna(0)


def vol_ratio(volume: pd.Series, *, window: int = 5) -> pd.Series:
    """Volume ratio: volume / MA(volume, window)."""
    vol_ma = ma(volume, window=window)
    return (volume / vol_ma.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)


def vol_ratio_cross(volume: pd.Series, *, short: int = 5, long: int = 20) -> pd.Series:
    """Ratio of short-window to long-window volume moving averages."""
    ma_short = ma(volume, window=short)
    ma_long = ma(volume, window=long)
    return (ma_short / ma_long.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
