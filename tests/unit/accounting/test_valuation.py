from __future__ import annotations

import pytest

from quant_core.accounting.types import AccountState, Position
from quant_core.accounting.valuation import mark_to_market, portfolio_equity, unrealized_pnl


def test_unrealized_pnl_long_position():
    position = Position(100.0, 10.0)
    assert unrealized_pnl(position, 12.0) == pytest.approx(200.0)


def test_unrealized_pnl_short_position():
    position = Position(-100.0, 10.0)
    assert unrealized_pnl(position, 8.0) == pytest.approx(200.0)


def test_mark_to_market_multiple_positions():
    account = AccountState(
        cash=0.0, positions={"AAA": Position(100.0, 10.0), "BBB": Position(-50.0, 5.0)}
    )
    result = mark_to_market(account, {"AAA": 12.0, "BBB": 4.0})
    assert result == {"AAA": pytest.approx(200.0), "BBB": pytest.approx(50.0)}


def test_mark_to_market_missing_price_raises():
    account = AccountState(cash=0.0, positions={"AAA": Position(100.0, 10.0)})
    with pytest.raises(KeyError):
        mark_to_market(account, {})


def test_portfolio_equity_hand_computed():
    account = AccountState(cash=1000.0, positions={"AAA": Position(100.0, 10.0)})
    result = portfolio_equity(account, {"AAA": 12.0})
    assert result == pytest.approx(1000.0 + 100.0 * 12.0)


def test_portfolio_equity_no_positions_is_just_cash():
    account = AccountState(cash=500.0, positions={})
    assert portfolio_equity(account, {}) == pytest.approx(500.0)


def test_portfolio_equity_missing_price_raises():
    account = AccountState(cash=0.0, positions={"AAA": Position(1.0, 1.0)})
    with pytest.raises(KeyError):
        portfolio_equity(account, {})
