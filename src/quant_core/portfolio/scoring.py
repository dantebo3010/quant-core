"""Score-to-weight transforms: three specific, named mappings from a
cross-sectional score to portfolio weights -- not a single vague
``score_weights`` (deliberately not provided; see
docs/domains/07-portfolio.md's "直接分配" note), since "proportional to
score", "proportional to rank", and "softmax over score" are genuinely
different, all-defensible conventions that give different portfolios,
and picking one silently as *the* default would hide that choice from
the caller.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core._validate import require_no_inf, require_positive


def rank_weights(scores: pd.Series, *, long_only: bool = True) -> np.ndarray:
    """Weights proportional to cross-sectional rank (``1`` = lowest score).

    ``long_only=True`` (default): ranks are shifted to start at 1 and
    normalized to sum to 1 -- every asset gets a positive weight, largest
    for the highest score. ``long_only=False``: ranks are centered
    (subtracting the mean rank) so low-score assets get negative weight
    and high-score assets positive, normalized so the sum of absolute
    weights is 1 (a long-short, dollar-neutral-by-construction portfolio
    when the number of assets is even; off by one unit's worth of rank
    otherwise, an unavoidable consequence of centering a discrete rank
    sequence, not a bug).
    """
    require_no_inf(scores.to_numpy(), name="rank_weights: scores")
    valid = scores.dropna()
    ranks = valid.rank(method="average")
    if long_only:
        weights = ranks / ranks.sum()
    else:
        centered = ranks - ranks.mean()
        denom = centered.abs().sum()
        weights = centered / denom if denom > 0 else centered
    return weights.reindex(scores.index, fill_value=0.0).to_numpy()


def zscore_weights(scores: pd.Series, *, long_short: bool = True) -> np.ndarray:
    """Weights proportional to the cross-sectional z-score of ``scores``.

    ``long_short=True`` (default): raw z-scores, normalized so the sum of
    absolute weights is 1 (positive weight for above-average scores,
    negative for below). ``long_short=False``: z-scores are clipped to
    non-negative (``max(z, 0)``) before normalizing to sum to 1 -- a
    long-only portfolio that holds only above-average-score assets.

    ``0.0`` weight for every asset when ``scores`` has zero cross-sectional
    variance (a z-score is undefined there, not "everyone gets equal
    weight" -- that would silently hide a degenerate score input).
    """
    require_no_inf(scores.to_numpy(), name="zscore_weights: scores")
    valid = scores.dropna()
    std = valid.std(ddof=0)
    if std == 0 or len(valid) < 2:
        return pd.Series(0.0, index=scores.index).to_numpy()
    z = (valid - valid.mean()) / std
    if not long_short:
        z = z.clip(lower=0.0)
    denom = z.sum() if not long_short else z.abs().sum()
    weights = z / denom if denom > 0 else z * 0.0
    return weights.reindex(scores.index, fill_value=0.0).to_numpy()


def softmax_weights(scores: pd.Series, *, temperature: float = 1.0) -> np.ndarray:
    """Long-only weights from a softmax over ``scores``:
    ``exp(scores/temperature) / sum(exp(scores/temperature))``.

    ``temperature`` defaults to ``1.0`` (a mathematically neutral choice,
    not a business one -- it only rescales how concentrated the result
    is; ``temperature -> 0`` approaches a one-hot top-score allocation,
    ``temperature -> inf`` approaches equal weight). Must be positive.
    NaN scores get ``0.0`` weight.
    """
    require_positive(temperature, name="softmax_weights: temperature")
    require_no_inf(scores.to_numpy(), name="softmax_weights: scores")
    valid = scores.dropna()
    shifted = valid - valid.max()  # numerical stability, does not change the result
    exp_scores = np.exp(shifted / temperature)
    weights = exp_scores / exp_scores.sum()
    return weights.reindex(scores.index, fill_value=0.0).to_numpy()
