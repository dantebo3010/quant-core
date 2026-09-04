"""Internal input-validation helpers shared across domain modules.

Not part of the public API. Domain modules call these to fail fast and
consistently rather than each hand-rolling shape/NaN checks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core.exceptions import InsufficientData


def require_series(x: object, name: str = "x") -> None:
    if not isinstance(x, pd.Series):
        raise TypeError(f"{name} must be a pandas Series, got {type(x).__name__}")


def require_dataframe(x: object, name: str = "x") -> None:
    if not isinstance(x, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame, got {type(x).__name__}")


def require_same_index(a: pd.Series, b: pd.Series, *, a_name: str = "a", b_name: str = "b") -> None:
    if not a.index.equals(b.index):
        from quant_core.exceptions import AlignmentError

        raise AlignmentError(f"{a_name} and {b_name} have different indices")


def require_min_periods(n_valid: int, min_periods: int, *, context: str = "") -> None:
    if n_valid < min_periods:
        suffix = f" ({context})" if context else ""
        raise InsufficientData(
            f"need at least {min_periods} valid observations, got {n_valid}{suffix}"
        )


def apply_nan_policy(x: pd.Series, policy: str) -> pd.Series:
    """Apply a NanPolicy ("propagate" | "omit" | "raise") to a Series."""
    if policy == "propagate":
        return x
    if policy == "omit":
        return x.dropna()
    if policy == "raise":
        if x.isna().any():
            raise ValueError("input contains NaN and nan_policy='raise'")
        return x
    raise ValueError(f"unknown nan_policy: {policy!r}")


def is_constant(x: np.ndarray | pd.Series, *, tol: float = 1e-12) -> bool:
    arr = np.asarray(x, dtype=float)
    valid = arr[~np.isnan(arr)]
    if valid.size == 0:
        return True
    return bool(np.nanmax(valid) - np.nanmin(valid) < tol)
