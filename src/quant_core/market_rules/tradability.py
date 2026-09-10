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

from quant_core._validate import require_no_inf


def _validate_tolerance(tolerance: float, *, name: str) -> None:
    if not np.isfinite(tolerance) or tolerance < 0 or tolerance >= 1:
        raise ValueError(f"{name}: tolerance must be finite and in [0, 1), got {tolerance!r}")


def _price_at_or_above(price: np.ndarray, limit: np.ndarray, tolerance: float) -> np.ndarray:
    return price >= limit * (1.0 - tolerance)


def _price_at_or_below(price: np.ndarray, limit: np.ndarray, tolerance: float) -> np.ndarray:
    return price <= limit * (1.0 + tolerance)


def is_buyable(
    price: np.ndarray,
    *,
    up_limit: np.ndarray | None = None,
    volume: np.ndarray | None = None,
    block_limit_up: bool = True,
    block_suspended: bool = True,
    tolerance: float = 0.001,
) -> np.ndarray:
    """Whether ``price`` is buyable: not at/above ``up_limit`` (within
    ``tolerance``) when ``block_limit_up``, and not suspended
    (``volume > 0``) when ``block_suspended``.

    Returns a boolean array (or 0-d array for scalar input) -- ``True``
    means buyable. See the module docstring for the tolerance and
    missing-field conventions.
    """
    price = np.asarray(price, dtype=float)
    _validate_tolerance(tolerance, name="is_buyable")
    require_no_inf(price, name="is_buyable: price")
    result = np.ones_like(price, dtype=bool)
    if block_limit_up and up_limit is not None:
        up_limit_arr = np.asarray(up_limit, dtype=float)
        require_no_inf(up_limit_arr, name="is_buyable: up_limit")
        blocked = _price_at_or_above(price, up_limit_arr, tolerance) & ~np.isnan(up_limit_arr)
        result &= ~blocked
    if block_suspended and volume is not None:
        volume_arr = np.asarray(volume, dtype=float)
        require_no_inf(volume_arr, name="is_buyable: volume")
        suspended = (volume_arr <= 0) & ~np.isnan(volume_arr)
        result &= ~suspended
    return result & ~np.isnan(price)


def is_sellable(
    price: np.ndarray,
    *,
    down_limit: np.ndarray | None = None,
    volume: np.ndarray | None = None,
    block_limit_down: bool = True,
    block_suspended: bool = True,
    tolerance: float = 0.001,
) -> np.ndarray:
    """Whether ``price`` is sellable: not at/below ``down_limit`` (within
    ``tolerance``) when ``block_limit_down``, and not suspended
    (``volume > 0``) when ``block_suspended``. Mirror of :func:`is_buyable`.
    """
    price = np.asarray(price, dtype=float)
    _validate_tolerance(tolerance, name="is_sellable")
    require_no_inf(price, name="is_sellable: price")
    result = np.ones_like(price, dtype=bool)
    if block_limit_down and down_limit is not None:
        down_limit_arr = np.asarray(down_limit, dtype=float)
        require_no_inf(down_limit_arr, name="is_sellable: down_limit")
        blocked = _price_at_or_below(price, down_limit_arr, tolerance) & ~np.isnan(down_limit_arr)
        result &= ~blocked
    if block_suspended and volume is not None:
        volume_arr = np.asarray(volume, dtype=float)
        require_no_inf(volume_arr, name="is_sellable: volume")
        suspended = (volume_arr <= 0) & ~np.isnan(volume_arr)
        result &= ~suspended
    return result & ~np.isnan(price)


def tradable_mask(
    price: np.ndarray,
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
    (``"buy"``/``"sell"`` are canonical; ``"long"``/``"short"`` remain
    compatibility aliases), matching the
    ``side: str = "long"`` convention SAA's own ``_exit_tradable`` source
    uses (case-insensitive).
    """
    side_lower = side.lower()
    if side_lower in {"buy", "long"}:
        return is_buyable(
            price,
            up_limit=up_limit,
            volume=volume,
            block_limit_up=block_limit,
            block_suspended=block_suspended,
            tolerance=tolerance,
        )
    if side_lower in {"sell", "short"}:
        return is_sellable(
            price,
            down_limit=down_limit,
            volume=volume,
            block_limit_down=block_limit,
            block_suspended=block_suspended,
            tolerance=tolerance,
        )
    raise ValueError(f"tradable_mask: side must be 'buy' or 'sell', got {side!r}")
