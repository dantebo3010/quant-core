"""Cross-sectional information coefficient (IC) and its summary statistics.

Consolidates four independent source implementations
(core/ic_core.py::cross_sectional_ic, core/_ic_kernels.py::
cross_sectional_ic_fast, core/fast_ic.py::_vectorized_rank_ic,
ml/platform/components/backtest/rolling_backtest.py::compute_cross_sectional_ic)
-- see docs/migration/inventory.md section 3, B3. The two disagreed on the
default minimum-observations threshold (5 vs 10); here it has no default.

Rank IC (Spearman) is computed via pandas rank + Pearson correlation on the
ranks, which is mathmatically identical to scipy.stats.spearmanr for
non-degenerate input and avoids scipy as a runtime dependency
(docs/migration/technical-spec.md section 2).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core._results import ICSummary
from quant_core._validate import require_dataframe


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation of two equal-length 1-D arrays, no scipy."""
    if np.std(a) < 1e-15 or np.std(b) < 1e-15:
        return np.nan
    c = np.corrcoef(a, b)[0, 1]
    return float(c) if np.isfinite(c) else np.nan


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

    factor_aligned = factor.loc[common_dates, common_symbols]
    returns_aligned = forward_returns.loc[common_dates, common_symbols]

    values = []
    for date in common_dates:
        fv = factor_aligned.loc[date].dropna()
        rv = returns_aligned.loc[date].reindex(fv.index).dropna()
        idx = fv.index.intersection(rv.index)
        fv = fv[idx].to_numpy(dtype=float)
        rv = rv[idx].to_numpy(dtype=float)
        if len(fv) < min_observations:
            values.append(np.nan)
            continue
        if method == "rank":
            fv = pd.Series(fv).rank().to_numpy()
            rv = pd.Series(rv).rank().to_numpy()
        values.append(_corr(fv, rv))

    return pd.Series(values, index=common_dates)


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
