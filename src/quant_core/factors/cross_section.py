"""Cross-sectional operators over wide (date x symbol) panels.

Consolidates four independent implementations found during migration
(analysis_v2 factors/cross_section_ops.py, indicators/kernels/cross_sectional.py,
core/preprocess.py, factors/expression/cross_sectional_ops.py) which disagreed
on several points -- documented per-function below and in
docs/migration/inventory.md section 3, B1. Every disagreement is resolved by
an explicit, no-default parameter rather than by picking a winner silently.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core._typing import TiesMethod, WinsorizeMethod, ZeroVariancePolicy
from quant_core._validate import require_dataframe


def cross_rank(
    panel: pd.DataFrame, *, method: TiesMethod = "average", clip: tuple[float, float] | None = None
) -> pd.DataFrame:
    """Cross-sectional percentile rank per date, in [0, 1].

    Parameters
    ----------
    panel : pd.DataFrame
        Wide panel, index=date, columns=symbol.
    method : {"average", "min", "max", "first"}
        Tie-breaking method, passed through to ``DataFrame.rank``.
    clip : (lo, hi) | None
        If given, clip the resulting percentile ranks to this range (the
        source's ``safe_rank`` used ``(0.01, 0.99)``; ``cross_rank`` itself
        did not clip). Default None reproduces the unclipped behavior.

    Returns
    -------
    pd.DataFrame
        Same shape as ``panel``. NaN inputs remain NaN.
    """
    require_dataframe(panel, "panel")
    result = panel.rank(axis=1, pct=True, na_option="keep", method=method)
    if clip is not None:
        result = result.clip(*clip)
    return result


def cross_zscore(
    panel: pd.DataFrame, *, ddof: int = 1, zero_variance: ZeroVariancePolicy = "nan"
) -> pd.DataFrame:
    """Cross-sectional z-score per date.

    Parameters
    ----------
    ddof : int
        Delta degrees of freedom for the standard deviation. The source
        implementations disagreed: ``factors/cross_section_ops.py`` used
        pandas' default ddof=1 in some call sites and ddof=0 in others;
        the numba kernel used ddof=1 explicitly. Default here is 1
        (pandas' own default and the more common convention).
    zero_variance : {"nan", "zero", "raise"}
        What to do when a date's cross-section has zero variance (e.g. all
        symbols report the same value, or only one valid observation).
        The three source implementations disagreed here too: one returned
        NaN, one effectively divided by ``eps`` (producing a huge but
        finite value), and standardize_panel returned 0.0. Default "nan"
        is the safer of the three -- a huge/misleading finite value is
        worse than a visible NaN, and this matches the majority of the
        source call sites.
    """
    require_dataframe(panel, "panel")
    mean = panel.mean(axis=1)
    std = panel.std(axis=1, ddof=ddof)

    if zero_variance == "raise":
        if (std.fillna(0) == 0).any():
            raise ValueError("cross_zscore: zero cross-sectional variance on some date(s)")
    elif zero_variance == "zero":
        zero_mask = std.fillna(0) == 0
        std_safe = std.replace(0, np.nan)
        out = panel.subtract(mean, axis=0).div(std_safe, axis=0)
        out.loc[zero_mask] = 0.0
        return out
    # "nan" (default): division by a NaN'd-out zero std naturally yields NaN
    std = std.replace(0, np.nan)
    return panel.subtract(mean, axis=0).div(std, axis=0)


def winsorize(
    panel: pd.DataFrame,
    *,
    method: WinsorizeMethod,
    limits: tuple[float, float] = (0.01, 0.01),
    mad_n: float = 3.0,
) -> pd.DataFrame:
    """Cross-sectional winsorization per date.

    Parameters
    ----------
    method : {"quantile", "mad"}
        No default -- the two methods give materially different results on
        heavy-tailed data and eight independent implementations in the
        source split roughly evenly between them (docs/migration/
        inventory.md B1). "quantile" clips at the ``limits`` percentiles.
        "mad" clips at ``median +/- mad_n * MAD * 1.4826`` (1.4826 makes MAD
        a consistent estimator of the standard deviation under normality).
    limits : (lo, hi)
        Only used when ``method="quantile"``. Fraction winsorized on each
        tail, e.g. (0.01, 0.01) clips the bottom and top 1%.
    mad_n : float
        Only used when ``method="mad"``. Number of scaled-MADs from the
        median before a value is clipped.
    """
    require_dataframe(panel, "panel")
    if method == "quantile":
        lo_q, hi_q = limits[0], 1.0 - limits[1]

        def _clip_quantile(row: pd.Series) -> pd.Series:
            valid = row.dropna()
            if valid.empty:
                return row
            lo, hi = np.quantile(valid.to_numpy(), [lo_q, hi_q])
            return row.clip(lo, hi)

        return panel.apply(_clip_quantile, axis=1)

    if method == "mad":

        def _clip_mad(row: pd.Series) -> pd.Series:
            valid = row.dropna()
            if len(valid) < 3:
                return row
            med = valid.median()
            mad = (valid - med).abs().median()
            if mad == 0 or np.isclose(mad, 0):
                mad = valid.std(ddof=1) / 1.4826
                if mad == 0 or np.isclose(mad, 0) or np.isnan(mad):
                    return row
            scale = mad * 1.4826
            return row.clip(med - mad_n * scale, med + mad_n * scale)

        return panel.apply(_clip_mad, axis=1)

    raise ValueError(f"winsorize: unknown method {method!r}, expected 'quantile' or 'mad'")


def demean(panel: pd.DataFrame, *, by: pd.Series) -> pd.DataFrame:
    """Subtract the group mean from each value, per date, per group.

    Parameters
    ----------
    panel : pd.DataFrame
        Wide panel, index=date, columns=symbol.
    by : pd.Series
        Group label per symbol (e.g. industry), indexed by symbol (a column
        label of ``panel``). Static across dates -- callers with a
        time-varying grouping should call this once per date-slice.
    """
    require_dataframe(panel, "panel")
    groups = by.reindex(panel.columns)
    result = panel.copy()
    for group_value in groups.dropna().unique():
        cols = groups.index[groups == group_value]
        cols = [c for c in cols if c in panel.columns]
        if not cols:
            continue
        sub = panel[cols]
        result[cols] = sub.subtract(sub.mean(axis=1), axis=0)
    return result


def quantile_bucket(panel: pd.DataFrame, *, n_buckets: int) -> pd.DataFrame:
    """Assign each value to one of ``n_buckets`` equal-frequency cross-
    sectional buckets per date, labeled 0 (lowest) .. n_buckets-1 (highest).

    NaN inputs produce NaN bucket labels. Ties are broken deterministically
    by column order before applying ``qcut`` so that, whenever at least
    ``n_buckets`` values are present, all requested equal-frequency buckets
    are represented.
    """
    require_dataframe(panel, "panel")
    if n_buckets <= 0:
        raise ValueError("quantile_bucket: n_buckets must be positive")

    def _bucket(row: pd.Series) -> pd.Series:
        valid = row.dropna()
        if len(valid) < n_buckets:
            return pd.Series(np.nan, index=row.index)
        try:
            tie_broken_ranks = valid.rank(method="first")
            labels = pd.qcut(tie_broken_ranks, n_buckets, labels=False)
        except ValueError:
            return pd.Series(np.nan, index=row.index)
        out = pd.Series(np.nan, index=row.index)
        out.loc[valid.index] = labels.astype(float)
        return out

    return panel.apply(_bucket, axis=1)
