"""Cross-sectional neutralization via OLS residuals."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core._validate import require_dataframe


def neutralize(
    panel: pd.DataFrame, *, industry: pd.Series, min_group_size: int = 10
) -> pd.DataFrame:
    """Industry-neutralize a factor panel via per-date OLS residuals.

    For each date, regresses the cross-sectional percentile rank of
    ``panel`` against one-hot industry dummies and returns the residuals.
    Dates with fewer than ``min_group_size`` valid observations, or with
    only one distinct industry present, are passed through unchanged
    (there is nothing to neutralize against).

    Parameters
    ----------
    panel : pd.DataFrame
        Wide panel, index=date, columns=symbol.
    industry : pd.Series
        Industry label per symbol, indexed by symbol.
    min_group_size : int
        Minimum valid observations required to attempt neutralization.
    """
    require_dataframe(panel, "panel")
    industry = industry.reindex(panel.columns)
    result = panel.copy() * np.nan

    for date in panel.index:
        row = panel.loc[date].dropna()
        if len(row) < min_group_size:
            continue
        labels = industry.reindex(row.index).fillna("UNKNOWN")
        dummies = pd.get_dummies(labels)
        if dummies.shape[1] < 2:
            result.loc[date, row.index] = row.to_numpy()
            continue
        y = row.rank(pct=True).to_numpy()
        try:
            beta, *_ = np.linalg.lstsq(dummies.to_numpy(dtype=float), y, rcond=None)
            resid = y - dummies.to_numpy(dtype=float) @ beta
            result.loc[date, row.index] = resid
        except np.linalg.LinAlgError:
            result.loc[date, row.index] = row.to_numpy()

    return result
