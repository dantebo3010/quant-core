"""Property tests for quant_core.accounting: the conservation identities
docs/domains/09-accounting.md's "会计恒等式" section names.
"""

from __future__ import annotations

import numpy as np
import pytest

from quant_core.accounting.ledger import apply_dividend, apply_fill, apply_split
from quant_core.accounting.types import AccountState, Dividend, Fill, Position, Split
from quant_core.accounting.valuation import portfolio_equity


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_apply_fill_cash_delta_matches_new_minus_old_cash(seed):
    rng = np.random.default_rng(seed)
    existing_qty = float(rng.normal(scale=100))
    existing_cost = float(rng.uniform(1, 50))
    account = AccountState(
        cash=float(rng.uniform(0, 100_000)),
        positions={"AAA": Position(existing_qty, existing_cost)},
    )
    fill = Fill("AAA", float(rng.normal(scale=100)), float(rng.uniform(1, 50)))
    fee = float(rng.uniform(0, 5))
    new_account, entry = apply_fill(account, fill, fee)
    assert new_account.cash == pytest.approx(account.cash + entry.cash_delta)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_apply_split_conserves_position_market_value_at_any_price(seed):
    rng = np.random.default_rng(seed)
    qty = float(rng.normal(scale=100))
    cost = float(rng.uniform(1, 50))
    ratio = float(rng.uniform(0.1, 5.0))
    account = AccountState(cash=0.0, positions={"AAA": Position(qty, cost)})
    new_account, _ = apply_split(account, Split("AAA", ratio))
    price = float(rng.uniform(1, 50))
    # Split conserves quantity*avg_cost (book value); it also preserves
    # quantity*price (market value) at ANY price, since both scale by
    # the same ratio inversely.
    old_value = account.positions["AAA"].quantity * price
    new_value = new_account.positions["AAA"].quantity * (price / ratio)
    assert new_value == pytest.approx(old_value)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_apply_dividend_then_equity_reflects_cash_only_change(seed):
    rng = np.random.default_rng(seed)
    qty = float(rng.normal(scale=100))
    account = AccountState(cash=1000.0, positions={"AAA": Position(qty, 10.0)})
    price = float(rng.uniform(1, 50))
    equity_before = portfolio_equity(account, {"AAA": price})
    new_account, entry = apply_dividend(account, Dividend("AAA", 0.3))
    equity_after = portfolio_equity(new_account, {"AAA": price})
    assert equity_after == pytest.approx(equity_before + entry.cash_delta)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_apply_fill_total_quantity_is_always_existing_plus_fill(seed):
    rng = np.random.default_rng(seed)
    existing_qty = float(rng.normal(scale=100))
    account = AccountState(cash=0.0, positions={"AAA": Position(existing_qty, 10.0)})
    fill_qty = float(rng.normal(scale=100))
    fill = Fill("AAA", fill_qty, float(rng.uniform(1, 50)))
    new_account, _ = apply_fill(account, fill, fee=0.0)
    new_qty = new_account.positions.get("AAA", Position(0.0, 0.0)).quantity
    assert new_qty == pytest.approx(existing_qty + fill_qty)
