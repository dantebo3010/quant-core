"""Trend and directional indicators."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core._panel import full_like, wrap_like
from quant_core._typing import Panel
from quant_core._validate import require_aligned
from quant_core.indicators.moving import ma
from quant_core.indicators.volatility import atr


def bias(close: Panel, *, window: int) -> Panel:
    """BIAS = (close - MA) / MA * 100."""
    ma_window = ma(close, window=window)
    return (close - ma_window) / ma_window.replace(0, np.nan) * 100


def roc(close: Panel, *, window: int = 12) -> Panel:
    """Rate of change, percent."""
    shifted = close.shift(window)
    with np.errstate(divide="ignore", invalid="ignore"):
        value = np.where(
            (shifted == 0) | np.isinf(shifted) | np.isinf(close),
            np.nan,
            (close - shifted) / shifted * 100,
        )
    return wrap_like(value, close)


def momentum(close: Panel, *, window: int = 10) -> Panel:
    """Price momentum: close - close.shift(window)."""
    return close - close.shift(window)


def sar(
    high: Panel,
    low: Panel,
    *,
    af_start: float = 0.02,
    af_increment: float = 0.02,
    af_max: float = 0.2,
) -> Panel:
    """Parabolic SAR. NaN entries are forward-filled before the recursion."""
    require_aligned(high, low, names=("high", "low"))
    if len(high) == 0:
        return full_like(high, np.nan)

    high_ffill = high.ffill()
    low_ffill = low.ffill()

    # The trend/ep/af recursion is row-by-row but each column is
    # independent, so it is run as one vectorized step per row over
    # (n_rows, n_symbols) arrays rather than one Python call per symbol. A
    # bare Series is treated as a single-column panel (n_rows, 1) and
    # squeezed back at the end.
    is_frame = isinstance(high, pd.DataFrame)
    h = high_ffill.to_numpy(dtype=float)
    lo = low_ffill.to_numpy(dtype=float)
    if not is_frame:
        h = h[:, None]
        lo = lo[:, None]
    n_rows, n_cols = h.shape

    result = np.zeros((n_rows, n_cols))
    ep = h[0].copy()
    af = np.full(n_cols, af_start)
    trend = np.ones(n_cols, dtype=int)
    result[0] = lo[0]

    for i in range(1, n_rows):
        result[i] = result[i - 1] + af * (ep - result[i - 1])
        sar_raw = result[i].copy()

        long_mask = trend == 1
        reverse_to_short = long_mask & (lo[i] < sar_raw)
        stay_long = long_mask & ~reverse_to_short
        short_mask = ~long_mask
        reverse_to_long = short_mask & (h[i] > sar_raw)
        stay_short = short_mask & ~reverse_to_long

        result[i] = np.where(reverse_to_short, ep, result[i])
        ep = np.where(reverse_to_short, lo[i], ep)
        af = np.where(reverse_to_short, af_start, af)
        trend = np.where(reverse_to_short, -1, trend)

        candidate_long = np.minimum(sar_raw, np.minimum(lo[i - 1], lo[i]))
        result[i] = np.where(stay_long, candidate_long, result[i])
        bump_long = stay_long & (h[i] > ep)
        ep = np.where(bump_long, h[i], ep)
        af = np.where(bump_long, np.minimum(af + af_increment, af_max), af)

        result[i] = np.where(reverse_to_long, ep, result[i])
        ep = np.where(reverse_to_long, h[i], ep)
        af = np.where(reverse_to_long, af_start, af)
        trend = np.where(reverse_to_long, 1, trend)

        candidate_short = np.maximum(sar_raw, np.maximum(h[i - 1], h[i]))
        result[i] = np.where(stay_short, candidate_short, result[i])
        bump_short = stay_short & (lo[i] < ep)
        ep = np.where(bump_short, lo[i], ep)
        af = np.where(bump_short, np.minimum(af + af_increment, af_max), af)

    value = result if is_frame else result[:, 0]
    return wrap_like(value, high)


def adx(high: Panel, low: Panel, close: Panel, *, window: int = 14) -> tuple[Panel, Panel, Panel]:
    """Average Directional Index. Returns (ADX, +DI, -DI)."""
    require_aligned(high, low, close, names=("high", "low", "close"))
    up_move = high - high.shift(1)
    down_move = low.shift(1) - low

    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0)

    tr_val = atr(high, low, close, window=1)

    smoothed_tr = tr_val.ewm(alpha=1 / window, adjust=False).mean()
    smoothed_plus_dm = plus_dm.ewm(alpha=1 / window, adjust=False).mean()
    smoothed_minus_dm = minus_dm.ewm(alpha=1 / window, adjust=False).mean()

    plus_di = wrap_like(
        np.where(smoothed_tr == 0, 0.0, 100 * smoothed_plus_dm / smoothed_tr), smoothed_tr
    )
    minus_di = wrap_like(
        np.where(smoothed_tr == 0, 0.0, 100 * smoothed_minus_dm / smoothed_tr), smoothed_tr
    )

    di_sum = plus_di + minus_di
    with np.errstate(invalid="ignore", divide="ignore"):
        dx_raw = 100 * (plus_di - minus_di).abs() / di_sum
    dx = dx_raw.where(di_sum != 0, 0.0)
    adx_val = ma(dx, window=window)
    adx_val.iloc[:window] = np.nan

    return adx_val, plus_di, minus_di


def dmi(high: Panel, low: Panel, close: Panel, *, window: int = 14) -> tuple[Panel, Panel]:
    """+DI and -DI only (thin wrapper over :func:`adx`)."""
    _, plus_di, minus_di = adx(high, low, close, window=window)
    return plus_di, minus_di


def ma_multi_align(close: Panel, *, windows: tuple[int, ...] = (5, 10, 20, 60)) -> Panel:
    """Multi-MA alignment score: product of (ma_short > ma_long) across
    consecutive window pairs. 1.0 = fully bullish-aligned."""
    mas = {w: ma(close, window=w) for w in windows}
    align = full_like(close, 1.0)
    for i in range(len(windows) - 1):
        w_short, w_long = windows[i], windows[i + 1]
        align = align * (mas[w_short] > mas[w_long]).astype(float)
    return align
