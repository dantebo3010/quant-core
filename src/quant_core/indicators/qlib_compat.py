"""Loose-warm-up (``min_periods=1``) rolling primitives matching real
Microsoft qlib's expression engine exactly.

``analysis_v2``'s ``qlib_alpha158_*`` factors are not a custom
reimplementation: they call real qlib (``qlib.contrib.data.handler.Alpha158``)
through a binary-dataset round-trip (see ``analysis_v2/indicators/qlib.py``).
Every qlib rolling operator (``Mean``/``Std``/``Sum``/``Max``/``Min``/
``Quantile``/``Rank``/``IdxMax``/``IdxMin``/``Slope``/``Rsquare``/``Resi``/
``Corr``) shares one base class, ``qlib.data.ops.Rolling``, whose
``_load_internal`` uses ``series.rolling(self.N, min_periods=1)`` -- loose
warm-up, not the strict ``min_periods=window`` this package's own
``ma``/``ts_std``/``ts_sum``/``highest``/``lowest``/``ts_rank``/``ts_slope``
already use for other (already frozen) callers. The two conventions are not
interchangeable, so this module exists alongside those rather than changing
them.

``qlib_ols_slope``/``qlib_ols_rsquare``/``qlib_ols_resi`` were verified
directly against qlib's own compiled ``rolling_slope``/``rolling_rsquare``/
``rolling_resi`` (Cython, source unavailable, called directly as the oracle)
on synthetic data; the rest are direct, unambiguous translations of
``Rolling._load_internal`` (there is nothing to reverse-engineer -- the
Python source above is the specification).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core._typing import Panel
from quant_core._validate import require_aligned, require_series_or_dataframe


def qlib_mean(series: Panel, *, window: int) -> Panel:
    require_series_or_dataframe(series, "series")
    return series.rolling(window, min_periods=1).mean()


def qlib_std(series: Panel, *, window: int) -> Panel:
    require_series_or_dataframe(series, "series")
    return series.rolling(window, min_periods=1).std()


def qlib_sum(series: Panel, *, window: int) -> Panel:
    require_series_or_dataframe(series, "series")
    return series.rolling(window, min_periods=1).sum()


def qlib_max(series: Panel, *, window: int) -> Panel:
    require_series_or_dataframe(series, "series")
    return series.rolling(window, min_periods=1).max()


def qlib_min(series: Panel, *, window: int) -> Panel:
    require_series_or_dataframe(series, "series")
    return series.rolling(window, min_periods=1).min()


def qlib_quantile(series: Panel, *, window: int, q: float) -> Panel:
    require_series_or_dataframe(series, "series")
    return series.rolling(window, min_periods=1).quantile(q)


def qlib_rank_pct(series: Panel, *, window: int) -> Panel:
    """Rolling percentile rank of the latest value, matching qlib's
    ``Rank`` operator (``.rolling(N, min_periods=1).rank(pct=True)``)."""

    require_series_or_dataframe(series, "series")
    return series.rolling(window, min_periods=1).rank(pct=True)


def _idx_extreme(series: Panel, *, window: int, which: str) -> Panel:
    fn = np.argmax if which == "max" else np.argmin

    def _apply(x: np.ndarray) -> float:
        return float(fn(x) + 1)

    return series.rolling(window, min_periods=1).apply(_apply, raw=True)


def qlib_idxmax(series: Panel, *, window: int) -> Panel:
    """1-indexed position of the trailing window's maximum, oldest bar = 1,
    most recent bar = window (or fewer during the loose warm-up). Matches
    qlib's ``IdxMax`` operator exactly (``x.argmax() + 1``)."""

    require_series_or_dataframe(series, "series")
    return _idx_extreme(series, window=window, which="max")


def qlib_idxmin(series: Panel, *, window: int) -> Panel:
    """See :func:`qlib_idxmax`; matches qlib's ``IdxMin`` (``x.argmin() + 1``)."""

    require_series_or_dataframe(series, "series")
    return _idx_extreme(series, window=window, which="min")


def _rolling_ols_1d(arr: np.ndarray, window: int, rettype: int) -> np.ndarray:
    """Vectorized loose-warmup rolling OLS over a 1-D array using sliding windows."""
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=float)
    w = max(1, int(window))
    if w < 2:
        return np.full(n, np.nan, dtype=float)

    padded = np.concatenate([np.full(w - 1, np.nan, dtype=float), arr.astype(float, copy=False)])
    win = np.lib.stride_tricks.sliding_window_view(padded, w)  # shape (n, w)
    mask = np.isfinite(win)
    counts = mask.sum(axis=1)
    valid = counts >= 2
    safe_n = np.where(valid, counts, 1)

    x = np.arange(w, dtype=float)
    y_clean = np.where(mask, win, 0.0)
    mx = (mask * x).sum(axis=1) / safe_n
    my = y_clean.sum(axis=1) / safe_n

    dx = np.where(mask, x - mx[:, None], 0.0)
    dy = np.where(mask, y_clean - my[:, None], 0.0)

    sxx = np.einsum("ij,ij->i", dx, dx)
    syy = np.einsum("ij,ij->i", dy, dy)
    sxy = np.einsum("ij,ij->i", dx, dy)

    std_x = np.sqrt(np.maximum(sxx / safe_n, 0.0))
    std_y = np.sqrt(np.maximum(syy / safe_n, 0.0))
    ok = valid & (std_x >= 1e-12) & (std_y >= 1e-12)
    safe_sxx = np.where(ok, sxx, 1.0)
    slope = np.where(ok, sxy / safe_sxx, np.nan)

    if rettype == 1:
        return slope

    if rettype == 3:
        safe_denom = np.where(ok & (syy > 0.0), sxx * syy, 1.0)
        return np.where(ok & (syy > 0.0), (sxy * sxy) / safe_denom, np.nan)

    # rettype == 0: residual of the last finite observation in each window
    intercept = my - slope * mx
    last_pos = w - 1 - np.argmax(mask[:, ::-1], axis=1)
    row_idx = np.arange(n)
    y_last = win[row_idx, last_pos]
    x_last = x[last_pos]
    return np.where(ok, y_last - (slope * x_last + intercept), np.nan)


def _apply_rolling_ols(series: Panel, *, window: int, rettype: int) -> Panel:
    require_series_or_dataframe(series, "series")
    if isinstance(series, pd.DataFrame):
        out = {
            col: _rolling_ols_1d(series[col].to_numpy(dtype=float, copy=False), window, rettype)
            for col in series.columns
        }
        return pd.DataFrame(out, index=series.index, columns=series.columns)
    res = _rolling_ols_1d(series.to_numpy(dtype=float, copy=False), window, rettype)
    return pd.Series(res, index=series.index, name=series.name, dtype=float)


def qlib_ols_slope(series: Panel, *, window: int) -> Panel:
    """Rolling OLS slope of ``series`` against its own 0..len-1 position
    within a loose (``min_periods=1``) growing-then-rolling window. Matches
    qlib's ``Slope`` operator exactly (verified against the real, compiled
    ``qlib.data.ops.rolling_slope``); distinct from :func:`quant_core.
    indicators.ts_slope`, which uses a strict warm-up for an unrelated,
    already-frozen caller."""

    return _apply_rolling_ols(series, window=window, rettype=1)


def qlib_ols_rsquare(series: Panel, *, window: int) -> Panel:
    """Matches qlib's ``Rsquare`` operator; see :func:`qlib_ols_slope`."""

    return _apply_rolling_ols(series, window=window, rettype=3)


def qlib_ols_resi(series: Panel, *, window: int) -> Panel:
    """Matches qlib's ``Resi`` operator (last-point regression residual);
    see :func:`qlib_ols_slope`."""

    return _apply_rolling_ols(series, window=window, rettype=0)


def qlib_corr(x: Panel, y: Panel, *, window: int) -> Panel:
    """Rolling Pearson correlation matching qlib's ``Corr`` operator: loose
    (``min_periods=1``) warm-up, and NaN wherever either side's own trailing
    std is within ``2e-5`` of zero (qlib's exact tolerance, applied to avoid
    the numerically unstable correlation of a near-constant series)."""

    require_aligned(x, y, names=("x", "y"))
    corr = x.rolling(window, min_periods=1).corr(y)
    near_zero = np.isclose(x.rolling(window, min_periods=1).std(), 0, atol=2e-05) | np.isclose(
        y.rolling(window, min_periods=1).std(), 0, atol=2e-05
    )
    return corr.mask(near_zero)


__all__ = [
    "qlib_corr",
    "qlib_idxmax",
    "qlib_idxmin",
    "qlib_max",
    "qlib_mean",
    "qlib_min",
    "qlib_ols_resi",
    "qlib_ols_rsquare",
    "qlib_ols_slope",
    "qlib_quantile",
    "qlib_rank_pct",
    "qlib_std",
    "qlib_sum",
]
