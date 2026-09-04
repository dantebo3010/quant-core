"""Time-series (single-symbol) rolling operators, WorldQuant/Tonghuashun
style. Ported from analysis_v2/factors/expression/functions.py's
element-level ts_* family and REF/DIFF/SLOPE/COUNT/EVERY/EXIST/BARSLAST/
BARSLASTCOUNT/CROSS -- see docs/migration/inventory.md B7.

Warm-up convention note (matches the source's own documented decision,
analysis_v2/factors/expression/functions.py's module docstring): the
source has two incompatible rolling warm-up conventions living side by
side -- SMA/HHV/LLV/SUM/COUNT use min_periods=1 (partial windows produce
a value), while ts_mean/ts_sum/ts_std/ts_max/ts_min/SLOPE use pandas'
default min_periods=window (strict). The source's own docstring explains
why this was NOT unified during a routine change: doing so silently
changes historical output for every downstream factor panel. This port
follows the same discipline -- every rolling function below takes an
explicit ``min_periods`` with a default matching its specific source
function, not a blanket choice.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core._validate import require_series


def ref(series: pd.Series, *, periods: int) -> pd.Series:
    """Lag: value from ``periods`` bars ago. Alias of ``series.shift(periods)``.

    ``periods`` must be >= 0 (REF looks backward only; use a plain
    negative ``.shift()`` if you deliberately want to look ahead, and
    think hard about whether you should).
    """
    if periods < 0:
        raise ValueError(f"ref: periods must be >= 0, got {periods}")
    return series.shift(periods)


def ts_diff(series: pd.Series, *, periods: int = 1) -> pd.Series:
    """Difference from ``periods`` bars ago: ``series - series.shift(periods)``."""
    require_series(series, "series")
    if periods < 0:
        raise ValueError(f"ts_diff: periods must be >= 0, got {periods}")
    return series.diff(periods)


def ts_sum(series: pd.Series, *, window: int, min_periods: int | None = None) -> pd.Series:
    """Rolling sum. ``min_periods`` defaults to ``window`` (strict, matches
    ts_sum in the source -- see module warm-up note)."""
    return series.rolling(window=window, min_periods=min_periods).sum()


def ts_std(series: pd.Series, *, window: int, ddof: int = 1, min_periods: int | None = None) -> pd.Series:
    """Rolling standard deviation. ``min_periods`` defaults to ``window``
    (strict, matches the source)."""
    return series.rolling(window=window, min_periods=min_periods).std(ddof=ddof)


def ts_slope(series: pd.Series, *, window: int) -> pd.Series:
    """Rolling OLS slope of ``series`` against a 0..window-1 time index.

    Strict warm-up (pandas default min_periods=window) -- matches the
    source's SLOPE, the one function in this family the source itself
    already used strict warm-up for.
    """
    require_series(series, "series")

    def _slope(x: np.ndarray) -> float:
        if len(x) < 2 or np.isnan(x).any():
            return np.nan
        return float(np.polyfit(np.arange(len(x)), x, deg=1)[0])

    return series.rolling(window=window).apply(_slope, raw=True)


def ts_rank(series: pd.Series, *, window: int) -> pd.Series:
    """Rolling percentile rank of the latest value within its trailing
    window, in [0, 1]. Ties are split (averaged between the count of
    strictly-lower and less-than-or-equal values), matching the source.

    NaN whenever the latest value itself is NaN, or fewer than 2 valid
    observations are in the window.
    """
    require_series(series, "series")

    def _rank(x: np.ndarray) -> float:
        if len(x) < 2 or np.isnan(x[-1]):
            return np.nan
        valid = x[~np.isnan(x)]
        if len(valid) < 2:
            return np.nan
        last = x[-1]
        rank_low = np.count_nonzero(valid < last) + 1
        rank_high = np.count_nonzero(valid <= last)
        return float((rank_low + rank_high) / 2.0 / len(x))

    return series.rolling(window=window).apply(_rank, raw=True)


def ts_count(condition: pd.Series, *, window: int, min_periods: int = 1) -> pd.Series:
    """Rolling count of True values in a boolean series.

    ``min_periods`` defaults to 1 (matches the source's COUNT, which
    intentionally uses a loose warm-up unlike ts_sum/ts_std above -- see
    module warm-up note).
    """
    return condition.rolling(window=window, min_periods=min_periods).sum()


def ts_all(condition: pd.Series, *, window: int, min_periods: int = 1) -> pd.Series:
    """Rolling "were all valid observations True" over a boolean series.
    NaN observations are excluded, not treated as False. All-NaN windows
    are NaN."""
    require_series(condition, "condition")

    def _all(x: np.ndarray) -> float:
        valid = x[~np.isnan(x)]
        if len(valid) == 0:
            return np.nan
        return float(np.all(valid))

    return condition.rolling(window=window, min_periods=min_periods).apply(_all, raw=True)


def ts_any(condition: pd.Series, *, window: int, min_periods: int = 1) -> pd.Series:
    """Rolling "was any valid observation True" over a boolean series.
    NaN observations are excluded, not treated as False. All-NaN windows
    are NaN."""
    require_series(condition, "condition")

    def _any(x: np.ndarray) -> float:
        valid = x[~np.isnan(x)]
        if len(valid) == 0:
            return np.nan
        return float(np.any(valid))

    return condition.rolling(window=window, min_periods=min_periods).apply(_any, raw=True)


def bars_since(condition: pd.Series) -> pd.Series:
    """Number of bars since ``condition`` was last True (0 if True right
    now). NaN in ``condition`` is treated as False (not "unknown" --
    the source's fillna(False) semantics, chosen because float NaN is
    truthy under naive numpy comparison and would otherwise be
    misinterpreted as a true event).

    Bars before the first True ever observed get
    ``len(condition)`` (i.e. "further back than the whole series"), not
    NaN -- matches the source exactly so downstream comparisons against
    a fixed threshold behave the same way.
    """
    require_series(condition, "condition")
    cond_bool = condition.fillna(False).astype(bool)
    idx = np.arange(len(condition))
    true_idx = np.where(cond_bool.to_numpy(), idx, -1)
    last_true = np.maximum.accumulate(true_idx)
    result = np.where(last_true >= 0, idx - last_true, len(condition))
    return pd.Series(result, index=condition.index)


def bars_since_count(condition: pd.Series) -> pd.Series:
    """Length of the current consecutive run of True values in
    ``condition`` (0 if the current bar is False or NaN; NaN resets the
    run rather than continuing it)."""
    require_series(condition, "condition")
    result = np.zeros(len(condition), dtype=int)
    count = 0
    values = condition.to_numpy()
    for i in range(len(values)):
        v = values[i]
        if pd.isna(v):
            count = 0
        elif v:
            count += 1
        else:
            count = 0
        result[i] = count
    return pd.Series(result, index=condition.index)


def cross(x: pd.Series, y: pd.Series) -> pd.Series:
    """True where ``x`` crosses above ``y`` on this bar (was <= on the
    previous bar, is > now). False (not NaN) wherever either series'
    previous value is NaN, since "crossed" cannot be true without a
    defined prior state.
    """
    x_prev = x.shift(1)
    y_prev = y.shift(1)
    return ((x > y) & (x_prev <= y_prev)).where(x_prev.notna() & y_prev.notna(), other=False)
