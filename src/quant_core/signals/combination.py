"""Combining multiple aligned signals into one."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core._validate import require_finite


def combine_signals(
    signals: list[pd.Series], weights: list[float] | None = None, method: str = "vote"
) -> pd.Series:
    """Combine several aligned direction signals ({-1, 0, 1} or continuous)
    into one.

    ``method``:

    - ``"vote"`` (default): ``sign(sum(weight_i * signal_i))`` -- an exact
      tie (weighted sum of zero) produces ``0``, not an arbitrary
      direction.
    - ``"mean"``: the weighted average of the signals directly (a
      continuous strength, not sign-collapsed).

    ``weights`` default to ``1.0`` for every signal (a mathematically
    neutral default -- unweighted vote/mean -- not a business choice).
    All signals must share the same index.

    Raises
    ------
    ValueError
        If ``signals`` is empty, indices disagree, ``weights`` length
        does not match ``signals``, or ``method`` is unrecognized.
    """
    if not signals:
        raise ValueError("combine_signals: signals must be non-empty")
    index = signals[0].index
    for s in signals[1:]:
        if not s.index.equals(index):
            raise ValueError("combine_signals: all signals must share the same index")
    if weights is None:
        weights = [1.0] * len(signals)
    elif len(weights) != len(signals):
        raise ValueError(
            f"combine_signals: weights length {len(weights)} does not match signals length {len(signals)}"
        )

    stacked = np.vstack([s.to_numpy(dtype=float) for s in signals])
    require_finite(stacked, name="combine_signals: signals")
    require_finite(np.asarray(weights, dtype=float), name="combine_signals: weights")
    weighted_sum = np.asarray(weights, dtype=float) @ stacked

    if method == "vote":
        result = np.sign(weighted_sum)
    elif method == "mean":
        weight_total = sum(weights)
        if weight_total == 0:
            raise ValueError("combine_signals: weights sum to zero, 'mean' is undefined")
        result = weighted_sum / weight_total
    else:
        raise ValueError(f"combine_signals: unknown method {method!r}, expected 'vote' or 'mean'")
    return pd.Series(result, index=index)
