"""Group-labeled operators: rank/zscore/neutralize against arbitrary
category labels (e.g. industry) rather than a full cross-section.

Ported from analysis_v2/factors/expression/phase2_ops.py -- see
docs/migration/inventory.md B8. Unlike
quant_core.factors.neutralize.neutralize (which regresses against a
one-hot industry dummy matrix per date on a wide panel), these operate on
a single flat Series plus a same-length group-label Series -- a different,
simpler shape used by the source's expression engine. Both are legitimate;
which one to use depends on what shape your data is already in.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core._validate import require_series


def vector_neut(y: pd.Series, x: pd.Series) -> pd.Series:
    """Orthogonalize ``y`` against a single regressor ``x`` (no
    intercept): ``y - beta * x`` where ``beta`` minimizes
    ``||y - beta*x||`` over the jointly-valid observations.

    Falls back to demeaning ``y`` (``y - mean(y)``) if ``x`` has ~zero
    norm (nothing to project onto). Returns all-NaN if fewer than 2
    jointly-valid observations exist.
    """
    require_series(y, "y")
    require_series(x, "x")
    mask = y.notna() & x.notna()
    if mask.sum() < 2:
        return pd.Series(np.nan, index=y.index)
    xv = x[mask].to_numpy(dtype=float)
    yv = y[mask].to_numpy(dtype=float)
    denom = float(np.dot(xv, xv))
    if denom < 1e-12:
        return y - y.mean()
    beta = float(np.dot(yv, xv) / denom)
    return y - beta * x


def group_neutralize(series: pd.Series, *, group: pd.Series) -> pd.Series:
    """Subtract each observation's group mean (e.g. de-mean within
    industry). ``group`` must share ``series``'s index."""
    require_series(series, "series")
    require_series(group, "group")
    return series - series.groupby(group).transform("mean")


def group_mean(series: pd.Series, *, group: pd.Series) -> pd.Series:
    """Each observation's group mean, broadcast back to the original shape."""
    require_series(series, "series")
    require_series(group, "group")
    return series.groupby(group).transform("mean")


def group_vector_neut(y: pd.Series, x: pd.Series, *, group: pd.Series) -> pd.Series:
    """``vector_neut`` followed by ``group_neutralize``: first remove the
    linear effect of ``x``, then remove each group's remaining mean."""
    return group_neutralize(vector_neut(y, x), group=group)


def group_rank(series: pd.Series, *, group: pd.Series) -> pd.Series:
    """Percentile rank of each observation within its own group, in (0, 1]."""
    require_series(series, "series")
    require_series(group, "group")
    return series.groupby(group).rank(pct=True)


def group_zscore(series: pd.Series, *, group: pd.Series, ddof: int = 1) -> pd.Series:
    """Z-score of each observation within its own group.

    The +1e-10 denominator floor (rather than NaN on zero within-group
    variance) is the source's own choice, kept as-is.
    """
    require_series(series, "series")
    require_series(group, "group")
    return series.groupby(group).transform(lambda s: (s - s.mean()) / (s.std(ddof=ddof) + 1e-10))
