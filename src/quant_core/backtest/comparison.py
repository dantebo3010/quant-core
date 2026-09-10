"""Comparing backtest result paths: aligning several equity curves for
inspection, and checking a vectorized path against an event-driven one.
"""

from __future__ import annotations

import pandas as pd

from quant_core._results import ReconciliationResult


def compare_paths(*equity_curves: pd.Series, normalize: bool = True) -> pd.DataFrame:
    """Align several equity curves into one DataFrame for comparison.

    ``normalize=True`` (default) rescales every curve so its first
    non-NaN value is ``1.0`` -- comparing *shape* (relative growth)
    regardless of each curve's starting NAV convention, which is usually
    what "compare paths" means. Pass ``False`` to compare raw levels
    instead. Columns take each Series' own ``.name`` when set and unique,
    otherwise ``"path_0"``, ``"path_1"``, etc.
    """
    names = []
    seen: set[str] = set()
    for i, curve in enumerate(equity_curves):
        name = curve.name if curve.name is not None and curve.name not in seen else f"path_{i}"
        names.append(name)
        seen.add(name)

    aligned = pd.concat(equity_curves, axis=1, keys=names)
    if normalize:
        first_valid = aligned.apply(
            lambda col: col.dropna().iloc[0] if col.notna().any() else float("nan")
        )
        aligned = aligned / first_valid
    return aligned


def reconcile_vectorized_and_event_results(
    vectorized: pd.Series, event_driven: pd.Series, tolerance: float
) -> ReconciliationResult:
    """Check that a vectorized backtest path and an event-driven backtest
    path agree within ``tolerance`` at every shared point.

    Raises
    ------
    ValueError
        If the two series do not share the same index -- a length or
        date mismatch is a setup error, not a numerical one, and should
        not be silently absorbed by dropping points.
    """
    if not vectorized.index.equals(event_driven.index):
        raise ValueError("reconcile_vectorized_and_event_results: series must share the same index")
    diff = (vectorized - event_driven).abs()
    max_diff = float(diff.max()) if not diff.empty else 0.0
    return ReconciliationResult(
        matches=max_diff <= tolerance, max_abs_diff=max_diff, n_compared=len(diff)
    )
