"""Threshold-based direction signals."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core._validate import require_finite


def threshold_signal(
    values: pd.Series,
    *,
    lower: float | None = None,
    upper: float | None = None,
    nan_policy: str = "propagate",
) -> pd.Series:
    """Direction signal from a value crossing fixed thresholds:
    ``1`` where ``values > upper``, ``-1`` where ``values < lower``,
    ``0`` otherwise.

    At least one of ``lower``/``upper`` must be given. Boundary values
    (``values == upper`` or ``values == lower``) are ``0`` (strict
    inequality both ways) -- a value sitting exactly on the threshold has
    not yet crossed it.

    ``nan_policy`` is ``"propagate"`` (default: NaN input produces NaN
    output) or ``"raise"`` (error on any NaN). This function does not
    offer the third, "omit" option most of this package's
    aggregate-shaped functions do (docs/versioning.md section 7): dropping
    rows would change the output's length and break index alignment with
    ``values``, which a same-shape signal transform must preserve.
    """
    if lower is None and upper is None:
        raise ValueError("threshold_signal: at least one of lower/upper must be given")
    if lower is not None:
        require_finite(lower, name="threshold_signal: lower")
    if upper is not None:
        require_finite(upper, name="threshold_signal: upper")
    if lower is not None and upper is not None and lower > upper:
        raise ValueError("threshold_signal: lower must not exceed upper")
    if nan_policy == "raise":
        if values.isna().any():
            raise ValueError("threshold_signal: values contains NaN and nan_policy='raise'")
    elif nan_policy != "propagate":
        raise ValueError(
            f"threshold_signal: unknown nan_policy {nan_policy!r}, expected 'propagate' or 'raise'"
        )

    result = pd.Series(0.0, index=values.index)
    if upper is not None:
        result = result.where(~(values > upper), 1.0)
    if lower is not None:
        result = result.where(~(values < lower), -1.0)
    return result.where(values.notna(), np.nan)
