"""Cross-sectional ranking signals: top-k membership and long/short
quantile buckets.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def top_k_signal(scores: pd.Series, k: int, *, long: bool = True, ties: str = "first") -> pd.Series:
    """Boolean membership in the top (``long=True``) or bottom
    (``long=False``) ``k`` scores.

    ``ties`` controls the tiebreak at the k-th boundary and defaults to
    ``"first"`` (earliest-in-``scores``-order wins), not this package's
    usual ``"average"`` default for ranks (docs/versioning.md section 7):
    ``"average"`` assigns tied entries the same fractional rank, which for
    a *count-based* cutoff either admits or excludes every tied entry
    together -- it cannot guarantee exactly ``k`` members, which is the
    whole point of "top-k". ``"first"`` is the only tie policy that keeps
    that guarantee (when ``k <= len(scores)``); pass ``"min"`` to
    (potentially) admit more than ``k`` on a tie instead of an arbitrary
    pick among them.

    NaN scores are never selected (treated as neither top nor bottom).
    """
    valid = scores.dropna()
    if k <= 0 or valid.empty:
        return pd.Series(False, index=scores.index)
    ascending = not long
    ranks = valid.rank(method=ties, ascending=ascending)
    selected = ranks <= k
    return selected.reindex(scores.index, fill_value=False)


def long_short_quantiles(scores: pd.Series, long_quantile: float, short_quantile: float) -> pd.Series:
    """Direction signal from cross-sectional quantile buckets: ``1`` for
    scores at or above the ``(1 - long_quantile)`` quantile of ``scores``,
    ``-1`` for scores at or below the ``short_quantile`` quantile, ``0``
    otherwise.

    Both quantile fractions are computed from ``scores``' own distribution
    (``numpy.quantile`` with linear interpolation), not from an external
    reference -- this is a cross-sectional bucket, not a fixed-value
    threshold (see :func:`quant_core.signals.threshold.threshold_signal`
    for that case). Boundary values are included (``>=``/``<=``, not
    strict) since a quantile cutoff is inclusive by construction: the
    quantile value itself belongs to its own bucket.

    Raises
    ------
    ValueError
        If ``long_quantile`` or ``short_quantile`` is not in ``(0, 1]``,
        or if they overlap (``short_quantile + long_quantile > 1``, which
        would place the same score in both buckets).
    """
    if not 0.0 < long_quantile <= 1.0:
        raise ValueError(f"long_quantile must be in (0, 1], got {long_quantile}")
    if not 0.0 < short_quantile <= 1.0:
        raise ValueError(f"short_quantile must be in (0, 1], got {short_quantile}")
    if long_quantile + short_quantile > 1.0:
        raise ValueError(
            f"long_quantile ({long_quantile}) + short_quantile ({short_quantile}) "
            "exceeds 1.0 -- the buckets would overlap"
        )

    valid = scores.dropna()
    result = pd.Series(0.0, index=scores.index)
    if valid.empty:
        return result.where(scores.notna(), np.nan)

    upper_cutoff = np.quantile(valid.to_numpy(), 1.0 - long_quantile)
    lower_cutoff = np.quantile(valid.to_numpy(), short_quantile)
    result = result.where(~(scores >= upper_cutoff), 1.0)
    result = result.where(~(scores <= lower_cutoff), -1.0)
    return result.where(scores.notna(), np.nan)
