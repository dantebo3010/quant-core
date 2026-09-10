"""Factor combination -- a pure weighted-sum primitive.

See docs/domains/03-factors.md: "只计算组合值，不根据历史效果自动选择权重"
-- this module does not fit, select, or backtest weights; it only combines
panels the caller has already decided how to weight.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping

import numpy as np

from quant_core._panel import full_like, wrap_like
from quant_core._typing import Panel
from quant_core._validate import require_aligned


def combine_factors(
    factors: Mapping[str, Panel],
    *,
    weights: Mapping[str, float] | None = None,
    normalize: bool = True,
) -> Panel:
    """Weighted sum of several factor panels, all aligned to the same
    shape.

    Parameters
    ----------
    factors : Mapping[str, pd.Series | pd.DataFrame]
        Non-empty; every value must share the same index (and, for a
        panel, columns) as every other value.
    weights : Mapping[str, float] | None
        Maps each key in ``factors`` to a weight; a key present in
        ``factors`` but absent from ``weights`` defaults to 1.0. None
        (the default) is equal-weight (all 1.0). A key in ``weights`` not
        present in ``factors`` raises ``ValueError``.
    normalize : bool
        If True (default), weights are rescaled to sum to 1 before
        combining, so the combined factor's scale does not depend on how
        many components went in. If False, weights are used exactly as
        given (or as 1.0, unweighted).

    Returns
    -------
    pd.Series | pd.DataFrame
        Same shape as every value in ``factors``.
    """
    if not factors:
        raise ValueError("combine_factors: factors must be non-empty")
    names = list(factors.keys())
    panels = [factors[name] for name in names]
    require_aligned(*panels, names=names)

    raw_weights = dict.fromkeys(names, 1.0)
    if weights is not None:
        unknown = set(weights) - set(names)
        if unknown:
            raise ValueError(f"combine_factors: weights key(s) not in factors: {sorted(unknown)}")
        raw_weights.update(weights)

    if normalize:
        total = sum(raw_weights[name] for name in names)
        if total == 0:
            raise ValueError("combine_factors: weights sum to zero, cannot normalize")
        used_weights = {name: raw_weights[name] / total for name in names}
    else:
        used_weights = raw_weights

    result = full_like(panels[0], 0.0)
    for name, panel in zip(names, panels, strict=True):
        result = result + used_weights[name] * panel
    return result


def _stack(panels: tuple[Panel, ...]) -> tuple[np.ndarray, Panel]:
    """Stack N aligned Series/DataFrames along a new leading axis (shape
    ``(N, n_rows)`` or ``(N, n_rows, n_cols)``), so an ``np.nan*``
    reduction along ``axis=0`` combines the N *arguments* elementwise --
    not ``pd.concat(panels, axis=1).reduce(axis=1)``, which is only
    correct when every argument is a plain Series: for two or more
    DataFrame arguments it flattens their columns together instead of
    reducing position-wise (the same hazard documented on
    ``quant_core._panel.elementwise_max``).
    """
    if not panels:
        raise ValueError("vec_*: at least one argument is required")
    require_aligned(*panels, names=[f"arg{i}" for i in range(len(panels))])
    return np.stack([p.to_numpy(dtype=float) for p in panels], axis=0), panels[0]


def _nan_reduce(fn, stacked: np.ndarray) -> np.ndarray:
    """Run an ``np.nan*`` reduction along axis 0, suppressing numpy's
    "All-NaN slice encountered" RuntimeWarning -- an all-NaN position is
    an expected input here (a date where every argument is missing for
    that symbol), not a warning-worthy anomaly, and ``np.errstate`` does
    not silence this particular warning (it is emitted via Python's
    ``warnings`` module, not the C-level floating-point-error mechanism)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return fn(stacked, axis=0)


def vec_avg(*series_args: Panel) -> Panel:
    """Elementwise mean across two or more aligned Series/DataFrames,
    ignoring NaN unless every argument is NaN at that position (matches
    ``pd.concat(series_args, axis=1).mean(axis=1)`` for Series arguments;
    see :func:`_stack` for why that formula itself is not reused
    directly)."""
    stacked, like = _stack(series_args)
    return wrap_like(_nan_reduce(np.nanmean, stacked), like)


def vec_sum(*series_args: Panel) -> Panel:
    """Elementwise sum across two or more aligned Series/DataFrames. A
    position where every argument is NaN sums to 0.0, not NaN -- this
    matches ``pd.concat(series_args, axis=1).sum(axis=1)``'s own
    (pandas-standard) treatment of an all-missing sum as zero."""
    stacked, like = _stack(series_args)
    return wrap_like(np.nansum(stacked, axis=0), like)


def vec_min(*series_args: Panel) -> Panel:
    """Elementwise minimum across two or more aligned Series/DataFrames,
    ignoring NaN unless every argument is NaN at that position."""
    stacked, like = _stack(series_args)
    return wrap_like(_nan_reduce(np.nanmin, stacked), like)


def vec_max(*series_args: Panel) -> Panel:
    """Elementwise maximum across two or more aligned Series/DataFrames,
    ignoring NaN unless every argument is NaN at that position."""
    stacked, like = _stack(series_args)
    return wrap_like(_nan_reduce(np.nanmax, stacked), like)
