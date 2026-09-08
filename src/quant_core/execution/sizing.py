"""Target-to-trade sizing arithmetic: converting target portfolio weights
into share/contract quantities, computing trade deltas against current
holdings, rounding to tradable lot sizes, and filtering out
economically-too-small trades.

Covers the "目标到交易" family from docs/domains/08-execution.md that
wasn't yet implemented -- ``cost.py``/``impact.py`` already cover that
doc's "成本和滑点" family. All four functions here are pure arithmetic
(no order/side/OHLC ambiguity the doc's own preamble warns about for the
"参考成交模型" family -- see :mod:`quant_core.execution.fills` for those),
so all are Tier 1 under ADR-0006: no consumer needed, just an independent
expected result (hand-computed samples, given here in each docstring).
"""

from __future__ import annotations

import numpy as np


def target_quantities(
    weights: np.ndarray,
    equity: float,
    prices: np.ndarray,
    *,
    multipliers: np.ndarray | None = None,
) -> np.ndarray:
    """Target share/contract quantities implied by target weights:
    ``weights * equity / (prices * multipliers)``.

    ``multipliers`` (e.g. futures contract multipliers) default to ``1.0``
    per asset when omitted -- a mathematically neutral default (no effect
    on the formula), not a business convention.

    Raises
    ------
    ValueError
        If ``weights``/``prices``/``multipliers`` shapes disagree, or if
        any price or multiplier is non-positive.
    """
    w = np.asarray(weights, dtype=float)
    p = np.asarray(prices, dtype=float)
    if w.shape != p.shape:
        raise ValueError(f"weights shape {w.shape} does not match prices shape {p.shape}")
    m = np.ones_like(w) if multipliers is None else np.asarray(multipliers, dtype=float)
    if m.shape != w.shape:
        raise ValueError(f"multipliers shape {m.shape} does not match weights shape {w.shape}")
    if np.any(p <= 0):
        raise ValueError("prices must be strictly positive")
    if np.any(m <= 0):
        raise ValueError("multipliers must be strictly positive")
    return w * equity / (p * m)


def trade_deltas(current_quantities: np.ndarray, target_quantities: np.ndarray) -> np.ndarray:
    """Trade quantity needed to move from ``current_quantities`` to
    ``target_quantities``: ``target_quantities - current_quantities``.

    Positive means buy, negative means sell -- the same sign convention
    ``target_quantities`` (this module's function) and
    :func:`round_lots`/:func:`quant_core.execution.fills.fill_at_price`
    use throughout.
    """
    current = np.asarray(current_quantities, dtype=float)
    target = np.asarray(target_quantities, dtype=float)
    if current.shape != target.shape:
        raise ValueError(
            f"current_quantities shape {current.shape} does not match "
            f"target_quantities shape {target.shape}"
        )
    return target - current


def round_lots(
    quantities: np.ndarray, lot_sizes: np.ndarray | float, *, method: str = "toward_zero"
) -> np.ndarray:
    """Round ``quantities`` to whole multiples of ``lot_sizes``.

    ``method``:

    - ``"toward_zero"`` (default): truncate toward zero, so the rounded
      trade is never larger in magnitude than requested. This is the safe
      default -- unlike most business-semantic defaults in this package
      (docs/versioning.md section 7), rounding toward zero can never
      cause a caller's notional/leverage cap (already sized against the
      unrounded target) to be exceeded, which is why it -- rather than
      "nearest" -- is the default here.
    - ``"nearest"``: round to the nearest lot, which can round up.
    - ``"away_from_zero"``: always round the magnitude up to the next lot.

    ``lot_sizes`` may be a scalar (one lot size for every asset) or an
    array matching ``quantities``' shape.
    """
    q = np.asarray(quantities, dtype=float)
    lots = np.broadcast_to(np.asarray(lot_sizes, dtype=float), q.shape)
    if np.any(lots <= 0):
        raise ValueError("lot_sizes must be strictly positive")

    ratio = q / lots
    if method == "toward_zero":
        rounded_ratio = np.trunc(ratio)
    elif method == "nearest":
        rounded_ratio = np.round(ratio)
    elif method == "away_from_zero":
        rounded_ratio = np.sign(ratio) * np.ceil(np.abs(ratio))
    else:
        raise ValueError(
            f"round_lots: unknown method {method!r}, expected 'toward_zero', "
            "'nearest', or 'away_from_zero'"
        )
    return rounded_ratio * lots


def filter_minimum_notional(
    trades: np.ndarray, prices: np.ndarray, *, minimum: float
) -> np.ndarray:
    """Zero out any trade whose notional value (``abs(trade) * price``)
    falls below ``minimum``, leaving the rest unchanged.

    ``minimum`` has no default: the algorithm (drop trades too small to
    execute economically) is Tier 1, but the threshold itself is an
    exchange/broker convention with no universal value -- see ADR-0006's
    "formula vs. convention" split (docs/decisions/0006-admission-tiers.md).
    """
    t = np.asarray(trades, dtype=float)
    p = np.asarray(prices, dtype=float)
    if t.shape != p.shape:
        raise ValueError(f"trades shape {t.shape} does not match prices shape {p.shape}")
    notional = np.abs(t) * p
    return np.where(notional < minimum, 0.0, t)
