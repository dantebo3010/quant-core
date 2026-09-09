"""Factor combination -- a pure weighted-sum primitive.

See docs/domains/03-factors.md: "只计算组合值，不根据历史效果自动选择权重"
-- this module does not fit, select, or backtest weights; it only combines
panels the caller has already decided how to weight.
"""

from __future__ import annotations

from collections.abc import Mapping

from quant_core._panel import full_like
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
    for name, panel in zip(names, panels):
        result = result + used_weights[name] * panel
    return result
