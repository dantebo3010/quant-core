"""Read-only valuation queries over an :class:`AccountState`: unrealized
P&L, mark-to-market, and total equity. None of these transition state.
"""

from __future__ import annotations

from quant_core._validate import require_positive
from quant_core.accounting.types import AccountState, Position


def unrealized_pnl(position: Position, price: float) -> float:
    """Unrealized P&L at ``price``: ``quantity * (price - avg_cost)``.
    Positive for a long position above its cost basis or a short position
    below it.
    """
    require_positive(price, name="unrealized_pnl: price")
    return position.quantity * (price - position.avg_cost)


def mark_to_market(account: AccountState, prices: dict[str, float]) -> dict[str, float]:
    """Per-symbol unrealized P&L for every position in ``account``, at
    the given ``prices``.

    Raises
    ------
    KeyError
        If ``prices`` is missing a price for a symbol ``account`` holds a
        position in -- silently skipping it would understate risk.
    """
    return {
        symbol: unrealized_pnl(position, prices[symbol])
        for symbol, position in account.positions.items()
    }


def portfolio_equity(account: AccountState, prices: dict[str, float]) -> float:
    """Total account equity: cash plus the market value of every
    position at ``prices``.

    Raises
    ------
    KeyError
        If ``prices`` is missing a price for a symbol ``account`` holds a
        position in.
    """
    market_value = sum(
        (unrealized_pnl(position, prices[symbol]) + position.quantity * position.avg_cost)
        for symbol, position in account.positions.items()
    )
    return account.cash + market_value
