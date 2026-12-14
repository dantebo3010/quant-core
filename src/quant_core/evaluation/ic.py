"""Cross-sectional information coefficient (IC) and its summary statistics.

Consolidates four independent source implementations
(core/ic_core.py::cross_sectional_ic, core/_ic_kernels.py::
cross_sectional_ic_fast, core/fast_ic.py::_vectorized_rank_ic,
ml/platform/components/backtest/rolling_backtest.py::compute_cross_sectional_ic)
-- see docs/migration/inventory.md section 3, B3. The two disagreed on the
default minimum-observations threshold (5 vs 10); here it has no default.

Rank IC (Spearman) is computed via exact row-wise ranking + Pearson correlation
on the ranks, which is mathematically identical to scipy.stats.spearmanr for
non-degenerate input and avoids scipy as a runtime dependency
(docs/migration/technical-spec.md section 2).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core._results import ICSummary
from quant_core._validate import require_dataframe


def _fast_row_rank(arr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Fast row-wise average rank matching ``pd.DataFrame.rank(axis=1)``.

    Uses a pure-NumPy ``argsort`` fast path for rows without ties (the common
    case for continuous floating-point factor/return panels) and falls back to
    exact tie-averaged ranking only for rows that contain ties.
    """
    n_rows, n_cols = arr.shape
    work = np.where(valid, arr, np.inf)
    order = np.argsort(work, axis=1, kind="quicksort")
    sorted_vals = np.take_along_axis(work, order, axis=1)

    has_ties = np.any(
        (sorted_vals[:, 1:] == sorted_vals[:, :-1]) & np.isfinite(sorted_vals[:, 1:]),
        axis=1,
    )
    has_valid_inf = np.any(valid & ~np.isfinite(arr), axis=1)
    needs_fallback = has_ties | has_valid_inf

    ranks = np.empty((n_rows, n_cols), dtype=float)
    row_idx = np.arange(n_rows)[:, None]
    ranks[row_idx, order] = np.arange(1, n_cols + 1, dtype=float)
    ranks = np.where(valid, ranks, np.nan)

    if np.any(needs_fallback):
        for i in np.flatnonzero(needs_fallback):
            row_masked = np.where(valid[i], arr[i], np.nan)
            ranks[i] = pd.Series(row_masked).rank().to_numpy(dtype=float, copy=False)

    return ranks


def _vectorized_row_corr(
    a: np.ndarray, b: np.ndarray, valid: np.ndarray, min_observations: int
) -> np.ndarray:
    """Vectorized row-wise Pearson correlation over jointly-valid entries."""
    counts = valid.sum(axis=1)
    enough = counts >= min_observations
    safe_n = np.where(enough, counts, 1)

    a_clean = np.where(valid, a, 0.0)
    b_clean = np.where(valid, b, 0.0)

    mean_a = a_clean.sum(axis=1) / safe_n
    mean_b = b_clean.sum(axis=1) / safe_n

    da = np.where(valid, a_clean - mean_a[:, None], 0.0)
    db = np.where(valid, b_clean - mean_b[:, None], 0.0)

    var_a = np.einsum("ij,ij->i", da, da) / safe_n
    var_b = np.einsum("ij,ij->i", db, db) / safe_n
    std_a = np.sqrt(np.maximum(var_a, 0.0))
    std_b = np.sqrt(np.maximum(var_b, 0.0))
    cov = np.einsum("ij,ij->i", da, db) / safe_n

    non_degenerate = enough & (std_a >= 1e-15) & (std_b >= 1e-15)
    denom = np.where(non_degenerate, std_a * std_b, 1.0)
    corr = np.where(non_degenerate, cov / denom, np.nan)
    return np.where(np.isfinite(corr), corr, np.nan)


def cross_sectional_ic(
    factor: pd.DataFrame,
    forward_returns: pd.DataFrame,
    *,
    method: str = "rank",
    min_observations: int,
) -> pd.Series:
    """Daily cross-sectional IC between a factor panel and forward returns.

    Parameters
    ----------
    factor, forward_returns : pd.DataFrame
        Wide panels (date x symbol). Aligned on their common dates and
        symbols; symbols/dates present in only one panel are dropped.
    method : {"rank", "pearson"}
        "rank" (default) computes Spearman rank correlation per date.
        "pearson" computes raw Pearson correlation.
    min_observations : int
        Minimum jointly-valid (factor, return) pairs required on a date
        for it to receive a non-NaN IC. No default -- the source
        disagreed (5 in core/ic_core.py, 10 in core/_ic_kernels.py); see
        CHANGELOG.md.

    Returns
    -------
    pd.Series
        Indexed by the common dates. NaN on dates with too few
        observations or zero variance in either side.
    """
    require_dataframe(factor, "factor")
    require_dataframe(forward_returns, "forward_returns")
    if method not in ("rank", "pearson"):
        raise ValueError(
            f"cross_sectional_ic: unknown method {method!r}, expected 'rank' or 'pearson'"
        )

    common_dates = factor.index.intersection(forward_returns.index)
    common_symbols = factor.columns.intersection(forward_returns.columns)
    if len(common_dates) == 0 or len(common_symbols) == 0:
        return pd.Series(dtype=float)

    f_arr = factor.loc[common_dates, common_symbols].to_numpy(dtype=float, copy=False)
    r_arr = forward_returns.loc[common_dates, common_symbols].to_numpy(dtype=float, copy=False)
    valid = (~np.isnan(f_arr)) & (~np.isnan(r_arr))

    if method == "rank":
        f_work = _fast_row_rank(f_arr, valid)
        r_work = _fast_row_rank(r_arr, valid)
    else:
        f_work = f_arr
        r_work = r_arr

    values = _vectorized_row_corr(f_work, r_work, valid, min_observations)
    return pd.Series(values, index=common_dates, dtype=float)


def ic_mean(ic_series: pd.Series) -> float:
    """Mean of the non-NaN IC values."""
    valid = ic_series.dropna()
    return float(valid.mean()) if len(valid) > 0 else 0.0


def ic_std(ic_series: pd.Series, *, ddof: int = 1) -> float:
    """Standard deviation of the non-NaN IC values."""
    valid = ic_series.dropna()
    return float(valid.std(ddof=ddof)) if len(valid) > 0 else 0.0


def ic_ir(ic_series: pd.Series) -> float:
    """IC Information Ratio = mean(IC) / std(IC).

    Returns 0.0 for an all-zero-mean degenerate series, +/-inf if the mean
    is nonzero but std is ~0 (a perfectly consistent nonzero IC).
    """
    valid = ic_series.dropna()
    if len(valid) == 0:
        return 0.0
    m = float(valid.mean())
    s = float(valid.std())
    if s < 1e-15:
        return 0.0 if m == 0 else (np.inf if m > 0 else -np.inf)
    return m / s


def ic_positive_ratio(ic_series: pd.Series) -> float:
    """Fraction of non-NaN IC values that are strictly positive."""
    valid = ic_series.dropna()
    return float((valid > 0).mean()) if len(valid) > 0 else 0.0


def ic_decay(ic_series: pd.Series, *, max_lag: int = 5) -> float:
    """Mean of the IC series' own lag-1..max_lag autocorrelation.

    A quick proxy for how persistent the IC signal is. Returns 0.0 if
    fewer than 11 valid observations are available.
    """
    valid = ic_series.dropna()
    if len(valid) <= 10:
        return 0.0
    lags = []
    for lag in range(1, min(max_lag, len(valid) // 2)):
        c = valid.corr(valid.shift(lag))
        lags.append(0.0 if np.isnan(c) else c)
    return float(np.mean(lags)) if lags else 0.0


def ic_summary(ic_series: pd.Series) -> ICSummary:
    """Bundle the common IC summary statistics into one result object."""
    valid = ic_series.dropna()
    return ICSummary(
        ic_series=ic_series,
        mean=ic_mean(ic_series),
        std=ic_std(ic_series),
        ir=ic_ir(ic_series),
        positive_ratio=ic_positive_ratio(ic_series),
        n_periods=len(valid),
    )
