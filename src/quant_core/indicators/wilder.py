"""Wilder-style recursive smoothing primitives.

TA-Lib's directional-movement family (PLUS_DM/MINUS_DM/PLUS_DI/MINUS_DI/DX/
ADX/ADXR), CMO, RSI and EMA each seed their recursive smoothing differently
from a naive ``series.ewm(adjust=False)`` (which seeds on the first raw
value with zero warm-up). Two conventions, confirmed against the real TA-Lib
C library on synthetic data (not assumed from documentation):

- :func:`wilder_sum_smooth`: seed = SUM of the first ``window - 1`` values,
  then ``prev - prev/window + x[t]``. This is what TA-Lib's standalone
  ``PLUS_DM``/``MINUS_DM`` use.
- :func:`wilder_mean_smooth`: seed = MEAN of the first ``window`` values,
  then ``prev*(window-1)/window + x[t]/window``. This is what TA-Lib's
  internal DI/DX/ADX pipeline uses for its own re-derived TR/DM smoothing,
  and what CMO and RSI use for their gain/loss averages.
- :func:`ema_seeded`: real TA-Lib EMA -- seed = SMA of the first ``window``
  values, not pandas' ``ewm(adjust=False)`` default (first raw value, no
  warm-up). Distinct from :func:`quant_core.indicators.ema`, which matches
  the source project's own (different, already-frozen) EMA convention.

All three take a ``skip`` count for series whose first ``skip`` rows are
structurally unavailable (e.g. a ``.diff()``-derived series has exactly one
leading NaN row) rather than dynamically probing for the first non-NaN row
per column -- consistent with the rest of this package's fixed, explicit
warm-up convention (see :func:`quant_core.indicators.atr`).
"""

from __future__ import annotations

import numpy as np

from quant_core._panel import full_like
from quant_core._typing import Panel
from quant_core._validate import require_series_or_dataframe


def wilder_sum_smooth(series: Panel, *, window: int, skip: int = 0) -> Panel:
    """Seed = sum of the first ``window - 1`` values after ``skip`` leading
    rows; recursion ``prev - prev/window + x[t]``."""

    require_series_or_dataframe(series, "series")
    if window <= 1:
        raise ValueError("wilder_sum_smooth: window must be > 1")
    n = len(series)
    pos = skip + window - 2
    out = full_like(series, np.nan)
    if pos >= n:
        return out
    seed = series.iloc[skip : skip + window - 1].sum()
    # The Wilder sum recursion (``prev - prev/window + x[t]``, coefficient 1
    # on the innovation) is *not* pandas' ``ewm(alpha=1/window)`` applied
    # directly (that recursion has coefficient ``alpha`` on the innovation
    # instead). It equals ``window`` times the analogous mean-scale EWM, so
    # seed the mean-scale series with ``seed / window`` and rescale after.
    tail = series.iloc[pos:].copy()
    tail.iloc[0] = seed / window
    smoothed_mean = tail.ewm(alpha=1.0 / window, adjust=False).mean()
    out.iloc[pos:] = (smoothed_mean * window).to_numpy()
    return out


def wilder_mean_smooth(series: Panel, *, window: int, skip: int = 0) -> Panel:
    """Seed = mean of the first ``window`` values after ``skip`` leading
    rows; recursion ``prev*(window-1)/window + x[t]/window``."""

    require_series_or_dataframe(series, "series")
    if window <= 0:
        raise ValueError("wilder_mean_smooth: window must be positive")
    n = len(series)
    pos = skip + window - 1
    out = full_like(series, np.nan)
    if pos >= n:
        return out
    seed = series.iloc[skip : skip + window].mean()
    tail = series.iloc[pos:].copy()
    tail.iloc[0] = seed
    smoothed = tail.ewm(alpha=1.0 / window, adjust=False).mean()
    out.iloc[pos:] = smoothed.to_numpy()
    return out


def ema_seeded(series: Panel, *, window: int, skip: int = 0) -> Panel:
    """Real TA-Lib EMA: seed = SMA of the first ``window`` values after
    ``skip`` leading rows, then the standard ``alpha = 2/(window+1)``
    recursion. See module docstring for why this differs from
    :func:`quant_core.indicators.ema`.

    ``skip`` matters when chaining this over another Wilder/EMA-seeded
    series that already has its own leading NaN block (e.g. TRIX/T3 feed
    ``ema_seeded`` its own output twice more): ``.mean()`` silently ignores
    NaN by default, so without ``skip`` a seed window straddling the NaN
    block would seed on fewer than ``window`` real values instead of being
    pushed out to where a full window is available.
    """

    require_series_or_dataframe(series, "series")
    if window <= 0:
        raise ValueError("ema_seeded: window must be positive")
    n = len(series)
    pos = skip + window - 1
    out = full_like(series, np.nan)
    if pos >= n:
        return out
    seed = series.iloc[skip : skip + window].mean()
    tail = series.iloc[pos:].copy()
    tail.iloc[0] = seed
    smoothed = tail.ewm(span=window, adjust=False).mean()
    out.iloc[pos:] = smoothed.to_numpy()
    return out


__all__ = ["ema_seeded", "wilder_mean_smooth", "wilder_sum_smooth"]
