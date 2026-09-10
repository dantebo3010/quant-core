"""Differential tests for the arithmetic identities in
quant_core.accounting.valuation/ledger that are Tier 1 (a single
unambiguous formula) even though the module as a whole picked average-cost
costing over FIFO/Decimal as an explicit, unresolved Tier-2 convention
(see quant_core.accounting.types's module docstring). Given that costing
convention, unrealized/realized P&L and equity are textbook arithmetic
with no second defensible formula -- checked here against an independent
hand-derived reference, not quant_core's own code path.
"""

from __future__ import annotations

import pytest

from quant_core.accounting.ledger import realized_pnl
from quant_core.accounting.types import AccountState, Fill, Position
from quant_core.accounting.valuation import mark_to_market, portfolio_equity, unrealized_pnl


@pytest.mark.parametrize(
    "quantity,avg_cost,price",
    [(100.0, 50.0, 55.0), (-100.0, 50.0, 45.0), (0.0, 0.0, 10.0), (50.0, 20.0, 20.0)],
)
def test_unrealized_pnl_matches_manual_formula(quantity, avg_cost, price):
    position = Position(quantity=quantity, avg_cost=avg_cost)
    ours = unrealized_pnl(position, price)
    ref = quantity * (price - avg_cost)
    assert ours == pytest.approx(ref)


def test_mark_to_market_and_portfolio_equity_match_manual_formula():
    account = AccountState(
        cash=1000.0,
        positions={
            "AAA": Position(quantity=100.0, avg_cost=50.0),
            "BBB": Position(quantity=-30.0, avg_cost=20.0),
        },
    )
    prices = {"AAA": 55.0, "BBB": 18.0}

    mtm = mark_to_market(account, prices)
    ref_mtm = {
        "AAA": 100.0 * (55.0 - 50.0),
        "BBB": -30.0 * (18.0 - 20.0),
    }
    assert mtm == pytest.approx(ref_mtm)

    equity = portfolio_equity(account, prices)
    ref_equity = account.cash + sum(
        pos.quantity * prices[sym] for sym, pos in account.positions.items()
    )
    assert equity == pytest.approx(ref_equity)


@pytest.mark.parametrize(
    "position_qty,position_cost,fill_qty,fill_price,expected",
    [
        # Selling part of a long position above cost: realizes profit on
        # the closed portion only.
        (100.0, 50.0, -40.0, 60.0, 40.0 * (60.0 - 50.0)),
        # Covering part of a short position below cost: realizes profit.
        (-100.0, 50.0, 40.0, 45.0, 40.0 * (50.0 - 45.0) * 1.0),
        # Adding to an existing long position: nothing closed, 0 realized.
        (100.0, 50.0, 20.0, 60.0, 0.0),
        # Opening a new position from flat: nothing closed, 0 realized.
        (0.0, 0.0, 50.0, 30.0, 0.0),
    ],
)
def test_realized_pnl_matches_manual_formula(
    position_qty, position_cost, fill_qty, fill_price, expected
):
    position = Position(quantity=position_qty, avg_cost=position_cost)
    fill = Fill(symbol="X", quantity=fill_qty, price=fill_price)
    assert realized_pnl(position, fill) == pytest.approx(expected)
