"""Liquidity/ADV-based position-sizing: converting an average-daily-volume
participation budget into per-asset portfolio weight caps, for use as the
``max_weights`` parameter of :mod:`quant_core.portfolio.optimization`'s
QP-based optimizers.
"""

from __future__ import annotations

import numpy as np

from quant_core._validate import require_finite, require_positive


def max_participation_weights(
    adv: np.ndarray, aum: float, *, max_participation: float
) -> np.ndarray:
    """Per-asset maximum portfolio weight implied by a participation-rate
    cap: ``max_participation * adv / aum`` -- the largest position (as a
    fraction of ``aum``) that could be built or unwound in a single day
    while trading no more than ``max_participation`` of that asset's
    average daily volume.

    Feed the result into any of :mod:`quant_core.portfolio.optimization`'s
    QP-based optimizers' ``max_weights`` parameter to turn this liquidity
    budget into an enforced per-asset upper bound on ``|w|``.

    ``max_participation`` has no default: how much of ADV a strategy is
    willing to trade in a single day is a liquidity-risk-tolerance choice,
    not a numerically-neutral constant (docs/versioning.md section 7).
    ``adv`` entries that are non-positive produce a ``0.0`` cap (an
    illiquid or untraded asset gets no capacity) rather than raising,
    since a zero/negative ADV is data, not a caller error.

    Raises
    ------
    ValueError
        If ``aum`` or ``max_participation`` is not positive.
    """
    require_positive(aum, name="max_participation_weights: aum")
    require_positive(max_participation, name="max_participation_weights: max_participation")
    adv_arr = np.asarray(adv, dtype=float)
    require_finite(adv_arr, name="max_participation_weights: adv")
    caps = max_participation * adv_arr / aum
    return np.where(adv_arr > 0, caps, 0.0)
