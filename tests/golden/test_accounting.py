"""Golden anchors for quant_core.accounting.

Batch 18 admitted this module as a Tier 2 exception (ADR-0006): the
average-cost basis, the float arithmetic, and the signed-quantity
convention are choices, not derivations. The scenario below walks one
position through every transition the module has -- open, add, dividend,
split, partial close, flip through zero -- and freezes the whole path, so
a change to any one convention shows up as a changed anchor rather than
as a quietly different backtest downstream.
"""

from __future__ import annotations

from types import MappingProxyType

from quant_core.accounting.ledger import (
    apply_cash_adjustment,
    apply_dividend,
    apply_fill,
    apply_split,
    realized_pnl,
)
from quant_core.accounting.types import AccountState, Dividend, Fill, Position, Split
from quant_core.accounting.valuation import mark_to_market, portfolio_equity, unrealized_pnl
from tests.golden._harness import assert_golden

RTOL = 1e-12
ATOL = 1e-12


def _snapshot(account: AccountState, symbol: str, entry) -> list[float]:
    position = account.positions.get(symbol, Position(0.0, 0.0))
    return [
        account.cash,
        position.quantity,
        position.avg_cost,
        entry.cash_delta,
        entry.realized_pnl,
    ]


def test_golden_position_lifecycle():
    account = AccountState(cash=100_000.0, positions=MappingProxyType({}))
    path: list[float] = []

    # Open 1000 @ 10.00, fee 5.00 (an A-share-shaped minimum commission).
    account, entry = apply_fill(account, Fill("600000.SH", 1000.0, 10.00), fee=5.00)
    path += _snapshot(account, "600000.SH", entry)

    # Add 500 @ 12.00 -- the basis must become the weighted average.
    account, entry = apply_fill(account, Fill("600000.SH", 500.0, 12.00), fee=3.00)
    path += _snapshot(account, "600000.SH", entry)

    # Cash dividend of 0.30/share on all 1500 shares.
    account, entry = apply_dividend(account, Dividend("600000.SH", 0.30))
    path += _snapshot(account, "600000.SH", entry)

    # 2-for-1 split: quantity doubles, basis halves, total basis conserved.
    account, entry = apply_split(account, Split("600000.SH", 2.0))
    path += _snapshot(account, "600000.SH", entry)

    # Close 2000 of 3000 @ 6.50 -- realizes P&L, leaves the basis alone.
    account, entry = apply_fill(account, Fill("600000.SH", -2000.0, 6.50), fee=8.00)
    path += _snapshot(account, "600000.SH", entry)

    # Sell 2500 against a 1000 long: closes the long and opens a 1500
    # short at the fill price (the flip-through-zero branch).
    account, entry = apply_fill(account, Fill("600000.SH", -2500.0, 7.00), fee=10.00)
    path += _snapshot(account, "600000.SH", entry)

    assert_golden("accounting.position_lifecycle", {"steps": 6}, path, rtol=RTOL, atol=ATOL)


def test_golden_realized_pnl_branches():
    long_position = Position(1000.0, 10.0)
    short_position = Position(-1000.0, 10.0)
    values = [
        # Adding in the same direction realizes nothing.
        realized_pnl(long_position, Fill("X", 500.0, 12.0)),
        # Partial and full closes of a long.
        realized_pnl(long_position, Fill("X", -400.0, 12.0)),
        realized_pnl(long_position, Fill("X", -1000.0, 9.0)),
        # A close larger than the position only realizes the closed part.
        realized_pnl(long_position, Fill("X", -1500.0, 12.0)),
        # A short covered below cost is a gain, above cost a loss.
        realized_pnl(short_position, Fill("X", 400.0, 9.0)),
        realized_pnl(short_position, Fill("X", 400.0, 11.0)),
        # No position, nothing to realize.
        realized_pnl(Position(0.0, 0.0), Fill("X", 100.0, 10.0)),
    ]
    assert_golden("accounting.realized_pnl_branches", {"cases": 7}, values, rtol=RTOL, atol=ATOL)


def test_golden_cash_adjustment():
    account = AccountState(cash=100.0, positions=MappingProxyType({}))
    new_account, entry = apply_cash_adjustment(account, -2.5)
    assert_golden(
        "accounting.cash_adjustment",
        {"amount": -2.5},
        [new_account.cash, entry.cash_delta, entry.realized_pnl],
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_valuation():
    account = AccountState(
        cash=25_000.0,
        positions=MappingProxyType(
            {
                "600000.SH": Position(2000.0, 10.50),
                "000001.SZ": Position(1000.0, 14.00),
                "300750.SZ": Position(-500.0, 180.00),
            }
        ),
    )
    prices = {"600000.SH": 11.20, "000001.SZ": 13.10, "300750.SZ": 175.00}
    marks = mark_to_market(account, prices)
    equity = portfolio_equity(account, prices)
    values = [marks[s] for s in sorted(marks)] + [
        equity,
        unrealized_pnl(Position(2000.0, 10.50), 11.20),
        unrealized_pnl(Position(-500.0, 180.00), 175.00),
    ]
    assert_golden("accounting.valuation", {"symbols": 3}, values, rtol=RTOL, atol=ATOL)
