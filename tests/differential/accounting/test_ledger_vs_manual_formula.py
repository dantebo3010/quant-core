"""Differential tests for the ledger state transitions that are Tier 1
(a single unambiguous formula given the module's average-cost-costing
convention) even though quant_core.accounting as a whole is a Tier-2
exception. apply_fill composes realized_pnl (already independently
verified in test_valuation_vs_manual_formula.py) with a weighted-average
cost-basis update; apply_dividend and apply_split are each one textbook
formula with no second defensible convention.
"""

from __future__ import annotations

import pytest

from quant_core.accounting.ledger import apply_dividend, apply_fill, apply_split
from quant_core.accounting.types import AccountState, Dividend, Fill, Position, Split


@pytest.mark.parametrize(
    "existing_qty,existing_cost,fill_qty,fill_price,fee",
    [
        (0.0, 0.0, 100.0, 50.0, 5.0),  # opening a new long position
        (100.0, 50.0, 50.0, 60.0, 2.0),  # adding to a long position
        (100.0, 50.0, -40.0, 60.0, 1.0),  # partial close, profit
        (100.0, 50.0, -150.0, 60.0, 1.0),  # close-and-flip to short
    ],
)
def test_apply_fill_matches_manual_formula(existing_qty, existing_cost, fill_qty, fill_price, fee):
    account = AccountState(cash=10_000.0, positions={"X": Position(existing_qty, existing_cost)})
    fill = Fill(symbol="X", quantity=fill_qty, price=fill_price)

    new_account, entry = apply_fill(account, fill, fee)

    # Realized P&L: closes min(|fill|, |existing|) of an opposite-signed position.
    if existing_qty == 0.0 or (existing_qty > 0) == (fill_qty > 0):
        ref_pnl = 0.0
    else:
        closed = min(abs(fill_qty), abs(existing_qty))
        direction = 1.0 if existing_qty > 0 else -1.0
        ref_pnl = closed * (fill_price - existing_cost) * direction

    new_qty = existing_qty + fill_qty
    if existing_qty == 0.0 or (existing_qty > 0) == (fill_qty > 0):
        ref_avg_cost = (
            (existing_qty * existing_cost + fill_qty * fill_price) / new_qty
            if new_qty != 0.0
            else 0.0
        )
    elif abs(fill_qty) <= abs(existing_qty):
        ref_avg_cost = existing_cost
    else:
        ref_avg_cost = fill_price  # flipped to the opposite side at the fill price

    ref_cash_delta = -fill_qty * fill_price - fee

    assert entry.realized_pnl == pytest.approx(ref_pnl)
    assert entry.cash_delta == pytest.approx(ref_cash_delta)
    assert new_account.positions["X"].quantity == pytest.approx(new_qty)
    assert new_account.positions["X"].avg_cost == pytest.approx(ref_avg_cost)
    assert new_account.cash == pytest.approx(account.cash + ref_cash_delta)


@pytest.mark.parametrize("quantity,amount_per_share", [(100.0, 0.5), (-50.0, 0.5), (0.0, 1.0)])
def test_apply_dividend_matches_manual_formula(quantity, amount_per_share):
    account = AccountState(cash=1000.0, positions={"X": Position(quantity, 10.0)})
    dividend = Dividend(symbol="X", amount_per_share=amount_per_share)

    new_account, entry = apply_dividend(account, dividend)

    ref_cash_delta = quantity * amount_per_share
    assert entry.cash_delta == pytest.approx(ref_cash_delta)
    assert entry.realized_pnl == pytest.approx(ref_cash_delta)
    assert new_account.cash == pytest.approx(account.cash + ref_cash_delta)
    # Position itself is unchanged by a cash dividend:
    assert new_account.positions["X"].quantity == pytest.approx(quantity)


@pytest.mark.parametrize("quantity,avg_cost,ratio", [(100.0, 50.0, 2.0), (100.0, 50.0, 0.5)])
def test_apply_split_matches_manual_formula(quantity, avg_cost, ratio):
    account = AccountState(cash=500.0, positions={"X": Position(quantity, avg_cost)})
    split = Split(symbol="X", ratio=ratio)

    new_account, entry = apply_split(account, split)

    ref_qty = quantity * ratio
    ref_cost = avg_cost / ratio
    assert new_account.positions["X"].quantity == pytest.approx(ref_qty)
    assert new_account.positions["X"].avg_cost == pytest.approx(ref_cost)
    # Total cost basis is conserved exactly by construction:
    assert new_account.positions["X"].quantity * new_account.positions[
        "X"
    ].avg_cost == pytest.approx(quantity * avg_cost)
    assert entry.cash_delta == pytest.approx(0.0)
    assert entry.realized_pnl == pytest.approx(0.0)
    assert new_account.cash == pytest.approx(account.cash)
