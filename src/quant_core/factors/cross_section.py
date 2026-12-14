"""Cross-sectional operators over wide (date x symbol) panels.

Consolidates four independent implementations found during migration
(analysis_v2 factors/cross_section_ops.py, indicators/kernels/cross_sectional.py,
core/preprocess.py, factors/expression/cross_sectional_ops.py) which disagreed
on several points -- documented per-function below and in
docs/migration/inventory.md section 3, B1. Every disagreement is resolved by
an explicit, no-default parameter rather than by picking a winner silently.
"""

from __future__ import annotations

import warnings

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
    if method not in ("quantile", "mad"):
        raise ValueError(f"winsorize: unknown method {method!r}, expected 'quantile' or 'mad'")

    if panel.empty:
        return panel.copy()

    arr = panel.to_numpy(dtype=float, copy=True)

    if method == "quantile":
        lo_q, hi_q = limits[0], 1.0 - limits[1]
        has_valid = np.any(~np.isnan(arr), axis=1)
        if np.any(has_valid):
            sub = arr[has_valid]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                bounds = np.nanquantile(sub, [lo_q, hi_q], axis=1)
            lo = bounds[0][:, None]
            hi = bounds[1][:, None]
            arr[has_valid] = np.clip(sub, lo, hi)
        return pd.DataFrame(arr, index=panel.index, columns=panel.columns)

    # method == "mad"
    valid_counts = np.sum(~np.isnan(arr), axis=1)
    eligible = valid_counts >= 3
    if np.any(eligible):
        sub = arr[eligible]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(sub, axis=1)
            mad = np.nanmedian(np.abs(sub - med[:, None]), axis=1)
            zero_mad = (mad == 0.0) | np.isclose(mad, 0.0)
            if np.any(zero_mad):
                fallback = np.nanstd(sub[zero_mad], axis=1, ddof=1) / 1.4826
                mad = mad.copy()
                mad[zero_mad] = fallback
        valid_scale = (~np.isnan(mad)) & (mad != 0.0) & (~np.isclose(mad, 0.0))
        if np.any(valid_scale):
            scale = mad[valid_scale] * 1.4826
            lo = (med[valid_scale] - mad_n * scale)[:, None]
            hi = (med[valid_scale] + mad_n * scale)[:, None]
            elig_idx = np.flatnonzero(eligible)[valid_scale]
            arr[elig_idx] = np.clip(arr[elig_idx], lo, hi)
    return pd.DataFrame(arr, index=panel.index, columns=panel.columns)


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

    if panel.empty:
        return panel.copy()

    arr = panel.to_numpy(dtype=float, copy=False)
    valid = ~np.isnan(arr)
    counts = valid.sum(axis=1)
    eligible = counts >= n_buckets

    out = np.full(arr.shape, np.nan, dtype=float)
    if np.any(eligible):
        sub = arr[eligible]
        sub_counts = counts[eligible]
        # NumPy mergesort places NaNs strictly after +inf while preserving
        # column order on ties, matching ``valid.rank(method="first")``.
        order = np.argsort(sub, axis=1, kind="mergesort")

        # Cache exact pd.qcut bucket labels per distinct valid count k so
        # boundary rounding matches pd.qcut bit-for-bit without per-row Series overhead.
        label_cache: dict[int, np.ndarray] = {}
        sub_out = np.full(sub.shape, np.nan, dtype=float)
        for i, k in enumerate(sub_counts):
            k_int = int(k)
            labels = label_cache.get(k_int)
            if labels is None:
                labels = np.asarray(
                    pd.qcut(np.arange(1, k_int + 1, dtype=float), n_buckets, labels=False),
                    dtype=float,
                )
                label_cache[k_int] = labels
            sub_out[i, order[i, :k_int]] = labels
        out[eligible] = sub_out

    return pd.DataFrame(out, index=panel.index, columns=panel.columns)
