"""Axis-polymorphic helpers shared by ``quant_core.indicators``.

Functions in that package accept a single price/volume series *or* a wide
(date x symbol) panel of them, with column-independent semantics: for any
such function ``f``, ``f(panel)[col] == f(panel[col])`` for every column
(enforced package-wide by tests/property/indicators/test_axis_polymorphism.py,
docs/migration/factor-core-plan.md decision D1).

Most pandas operations already satisfy this for a DataFrame without any
change -- ``.rolling()``, ``.ewm()``, elementwise arithmetic, ``.where()``,
``.shift()`` and ``.rolling().apply(..., raw=True)`` all operate per column.
The handful that do not are collected here: wrapping a raw ndarray computed
via ``.to_numpy()`` back into the caller's shape, filling a constant result,
building a broadcastable row-position panel, elementwise max/min across
several inputs (``pd.concat(..., axis=1).max(axis=1)`` does the wrong thing
for two DataFrame arguments -- it flattens their columns together instead of
comparing the two panels position-wise), and broadcasting a per-column
boolean reduction back across all rows.

Internal module; not part of the public API.
"""

from __future__ import annotations

from functools import reduce

import numpy as np
import pandas as pd

from quant_core._typing import Panel


def wrap_like(value: np.ndarray, like: Panel) -> Panel:
    """Wrap a raw ndarray (same shape as ``like``) back into ``like``'s type."""
    if isinstance(like, pd.DataFrame):
        return pd.DataFrame(value, index=like.index, columns=like.columns)
    return pd.Series(value, index=like.index)


def full_like(like: Panel, fill_value: object) -> Panel:
    """Constant-filled Series/DataFrame matching ``like``'s shape."""
    if isinstance(like, pd.DataFrame):
        return pd.DataFrame(fill_value, index=like.index, columns=like.columns)
    return pd.Series(fill_value, index=like.index)


def row_positions_like(like: Panel) -> Panel:
    """0..n-1 row position, broadcast across columns for a DataFrame."""
    positions = np.arange(len(like))
    if isinstance(like, pd.DataFrame):
        return pd.DataFrame(
            np.broadcast_to(positions[:, None], like.shape).copy(),
            index=like.index,
            columns=like.columns,
        )
    return pd.Series(positions, index=like.index)


def elementwise_max(*panels: Panel) -> Panel:
    """Elementwise maximum across two or more aligned Series/DataFrames,
    ignoring NaN unless every argument is NaN at that position (matches
    ``pd.concat(panels, axis=1).max(axis=1, skipna=True)``'s per-row
    behavior -- ``np.maximum`` would instead propagate any NaN).

    Not ``pd.concat(panels, axis=1).max(axis=1)`` itself -- that flattens a
    DataFrame argument's columns together instead of comparing panels
    position-wise, and silently produces the wrong shape when more than one
    argument is a DataFrame.
    """
    return reduce(np.fmax, panels)


def elementwise_min(*panels: Panel) -> Panel:
    """Elementwise minimum across two or more aligned Series/DataFrames,
    ignoring NaN unless every argument is NaN at that position (see
    :func:`elementwise_max`)."""
    return reduce(np.fmin, panels)


def reduce_any(mask: Panel) -> bool:
    """True if any element of ``mask`` is True, regardless of its ndim.

    ``mask.any()`` alone is not this: for a DataFrame it reduces only along
    the row axis and returns a per-column Series, not a single bool.
    """
    return bool(np.asarray(mask).any())


def reduce_all(mask: Panel) -> bool:
    """True if every element of ``mask`` is True, regardless of its ndim."""
    return bool(np.asarray(mask).all())


def broadcast_column_reduction(like: Panel, reduction: Panel) -> Panel:
    """Broadcast a per-column (or scalar) boolean reduction back to
    ``like``'s full shape.

    ``reduction`` is what ``like.isna().all()`` produces: a single bool for
    a Series, or a per-column bool Series (indexed by columns) for a
    DataFrame. Ordinary pandas alignment (``DataFrame | Series`` aligns the
    Series' index against the DataFrame's columns and broadcasts down every
    row) does the rest.
    """
    return full_like(like, False) | reduction
