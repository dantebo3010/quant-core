"""Tradability judgment: given a price, a limit-up/limit-down price, and a
volume flag, can this asset be bought/sold on this bar, and how much.

Per ADR-0005, ``up_limit``/``down_limit`` are always supplied by the
caller (a bar field), never inferred here from a percentage: which board
uses which limit percentage is a business/regulatory convention that has
changed historically and differs by board (main board 10%, ChiNext/STAR
20%, ST 5%, in the A-share case) -- reconstructing it from a percentage
table would bake an unauditable assumption into core. This module answers
only "given the limit price, is this bar tradable" -- see
:mod:`quant_core.execution` for the (separate) percentage-lookup that
would produce that limit price, which stays a business-repository concern.

Two real, independent implementations exist and were compared while
writing this module: ``analysis_v2/indicators/price_limit.py`` (board-type
percentage lookup + a ``pct - 0.001`` tolerance band on the price change)
and ``short-alpha-admission/execution/accounting.py::_exit_tradable``
(direct ``up_limit``/``down_limit`` bar fields + a ``0.999``/``1.001``
multiplicative tolerance). A third implementation named in ADR-0005,
``jk2bt/api/limit_api.py``, could not be compared: the ``jk2bt`` repository
is public but currently empty (checked directly, not assumed). This
module follows the SAA shape (a limit *price*, not a percentage, is the
input) since that is the one ADR-0005 commits core to; the tolerance is
parameterized (``tolerance``) rather than hardcoded, since analysis_v2's
0.001 (additive, on a fractional change) and SAA's 0.001 (multiplicative,
on a price ratio) are numerically close but not the same formula, and
neither is obviously the one true convention.

A missing (``None``) threshold or volume does not raise: it means "this
specific block condition cannot be evaluated", so that check is skipped
(neither blocks nor is it a NaN-shaped failure) -- source-faithful to
how both real implementations treat missing bar fields, and useful for
the dirty real-world data both were written to handle.
"""

from __future__ import annotations

import numpy as np


def _price_at_or_above(price: np.ndarray, limit: np.ndarray, tolerance: float) -> np.ndarray:
    return price >= limit * (1.0 - tolerance)


def _price_at_or_below(price: np.ndarray, limit: np.ndarray, tolerance: float) -> np.ndarray:
    return price <= limit * (1.0 + tolerance)


def is_buyable(
    close: np.ndarray,
    *,
    up_limit: np.ndarray | None = None,
    volume: np.ndarray | None = None,
    block_limit_up: bool = True,
    block_suspended: bool = True,
    tolerance: float = 0.001,
) -> np.ndarray:
    """Whether ``close`` is buyable: not at/above ``up_limit`` (within
    ``tolerance``) when ``block_limit_up``, and not suspended
    (``volume > 0``) when ``block_suspended``.

    Returns a boolean array (or 0-d array for scalar input) -- ``True``
    means buyable. See the module docstring for the tolerance and
    missing-field conventions.
    """
    close = np.asarray(close, dtype=float)
    result = np.ones_like(close, dtype=bool)
    if block_limit_up and up_limit is not None:
        up_limit_arr = np.asarray(up_limit, dtype=float)
        blocked = _price_at_or_above(close, up_limit_arr, tolerance) & ~np.isnan(up_limit_arr)
        result &= ~blocked
    if block_suspended and volume is not None:
        volume_arr = np.asarray(volume, dtype=float)
        suspended = (volume_arr <= 0) & ~np.isnan(volume_arr)
        result &= ~suspended
    return result & ~np.isnan(close)


def is_sellable(
    close: np.ndarray,
    *,
    down_limit: np.ndarray | None = None,
    volume: np.ndarray | None = None,
    block_limit_down: bool = True,
    block_suspended: bool = True,
    tolerance: float = 0.001,
) -> np.ndarray:
    """Whether ``close`` is sellable: not at/below ``down_limit`` (within
    ``tolerance``) when ``block_limit_down``, and not suspended
    (``volume > 0``) when ``block_suspended``. Mirror of :func:`is_buyable`.
    """
    close = np.asarray(close, dtype=float)
    result = np.ones_like(close, dtype=bool)
    if block_limit_down and down_limit is not None:
        down_limit_arr = np.asarray(down_limit, dtype=float)
        blocked = _price_at_or_below(close, down_limit_arr, tolerance) & ~np.isnan(down_limit_arr)
        result &= ~blocked
    if block_suspended and volume is not None:
        volume_arr = np.asarray(volume, dtype=float)
        suspended = (volume_arr <= 0) & ~np.isnan(volume_arr)
        result &= ~suspended
    return result & ~np.isnan(close)


def tradable_mask(
    close: np.ndarray,
    *,
    side: str,
    up_limit: np.ndarray | None = None,
    down_limit: np.ndarray | None = None,
    volume: np.ndarray | None = None,
    block_limit: bool = True,
    block_suspended: bool = True,
    tolerance: float = 0.001,
) -> np.ndarray:
    """Dispatch to :func:`is_buyable`/:func:`is_sellable` by ``side``
    (``"long"`` -> buyable, ``"short"`` -> sellable), matching the
    ``side: str = "long"`` convention SAA's own ``_exit_tradable`` source
    uses (case-insensitive).
    """
    side_lower = side.lower()
    if side_lower == "long":
        return is_buyable(
            close,
            up_limit=up_limit,
            volume=volume,
            block_limit_up=block_limit,
            block_suspended=block_suspended,
            tolerance=tolerance,
        )
    if side_lower == "short":
        return is_sellable(
            close,
            down_limit=down_limit,
            volume=volume,
            block_limit_down=block_limit,
            block_suspended=block_suspended,
            tolerance=tolerance,
        )
    raise ValueError(f"tradable_mask: side must be 'long' or 'short', got {side!r}")
