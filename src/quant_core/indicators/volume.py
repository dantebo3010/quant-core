"""Volume-based indicators."""

from __future__ import annotations

import numpy as np

from quant_core._panel import broadcast_column_reduction, full_like, reduce_any, wrap_like
from quant_core._typing import Panel
from quant_core._validate import require_aligned
from quant_core.indicators.moving import ma


def obv(close: Panel, volume: Panel) -> Panel:
    """On-Balance Volume: cumulative signed volume."""
    require_aligned(close, volume, names=("close", "volume"))
    if reduce_any(volume < 0):
        raise ValueError("obv: volume contains negative values")
    direction = np.sign(close.diff())
    # direction's row 0 is always NaN (diff of the first bar is undefined);
    # override it to 0 so OBV still starts accumulating from day 1, but only
    # where close itself has a real value on day 0.
    first_row_valid = close.iloc[[0]].notna()
    zero_or_nan = full_like(direction, 0.0).iloc[[0]].where(first_row_valid, other=np.nan)
    direction.iloc[[0]] = zero_or_nan
    return (volume * direction).cumsum()


def vwma(close: Panel, volume: Panel, *, window: int = 20) -> Panel:
    """Volume-Weighted Moving Average."""
    require_aligned(close, volume, names=("close", "volume"))
    pv = close * volume
    pv_sum = pv.rolling(window=window).sum()
    vol_sum = volume.rolling(window=window).sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        value = np.where(vol_sum == 0, np.nan, pv_sum / vol_sum)
    return wrap_like(value, close)


def mfi(high: Panel, low: Panel, close: Panel, volume: Panel, *, window: int = 14) -> Panel:
    """Money Flow Index in [0, 100]."""
    require_aligned(high, low, close, volume, names=("high", "low", "close", "volume"))
    tp = (high + low + close) / 3
    mf = tp * volume
    tp_prev = tp.shift(1)
    unknown = tp.isna() | tp_prev.isna()
    positive_mf = mf.where((tp > tp_prev) & ~unknown, 0).rolling(window=window).sum()
    negative_mf = mf.where((tp < tp_prev) & ~unknown, 0).rolling(window=window).sum()

    ratio = np.where(
        negative_mf == 0, np.where(positive_mf == 0, np.nan, np.inf), positive_mf / negative_mf
    )
    return wrap_like(100 - (100 / (1 + ratio)), close)


def cmf(high: Panel, low: Panel, close: Panel, volume: Panel, *, window: int = 20) -> Panel:
    """Chaikin Money Flow."""
    require_aligned(high, low, close, volume, names=("high", "low", "close", "volume"))
    hl = (high - low).replace(0, np.nan)
    mfm = (((close - low) - (high - close)) / hl).clip(-1.0, 1.0)
    mfv = mfm * volume
    vol_sum = volume.rolling(window=window).sum().replace(0, np.nan)
    return mfv.rolling(window=window).sum() / vol_sum


def force_index(close: Panel, volume: Panel) -> Panel:
    """Force Index: (close - close.shift(1)) * volume."""
    require_aligned(close, volume, names=("close", "volume"))
    if reduce_any(volume < 0):
        raise ValueError("force_index: volume contains negative values")
    diff = (close - close.shift(1)).replace([np.inf, -np.inf], np.nan)
    result = (diff * volume).fillna(0)
    # .fillna(0) above would turn "no data at all" into a false 0 signal
    # instead of "unknown"; mask each column back to NaN wherever close or
    # volume was entirely missing for it (a single column-independent
    # AlignmentError-free check, not a per-column Python branch).
    all_nan_input = broadcast_column_reduction(close, close.isna().all() | volume.isna().all())
    return result.where(~all_nan_input, other=np.nan)


def vol_ratio(volume: Panel, *, window: int = 5) -> Panel:
    """Volume ratio: volume / MA(volume, window)."""
    vol_ma = ma(volume, window=window)
    return (volume / vol_ma.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)


def vol_ratio_cross(volume: Panel, *, short: int = 5, long: int = 20) -> Panel:
    """Ratio of short-window to long-window volume moving averages."""
    ma_short = ma(volume, window=short)
    ma_long = ma(volume, window=long)
    return (ma_short / ma_long.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
