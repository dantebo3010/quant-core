"""quant_core.accounting: pure state transitions and valuation for a cash
account and its positions -- given an explicit old state and a financial
event, compute the new state and what changed.

See docs/domains/09-accounting.md and ADR framing in
:mod:`quant_core.accounting.types`'s module docstring: this module picks
one concrete convention (average-cost costing, float arithmetic, signed
quantities) where the domain doc explicitly left the choice open, without
the two-real-consumer evidence ADR-0004 normally requires for such
choices -- an acknowledged exception (Batch 18's CHANGELOG.md entry), not
a silent departure. FIFO costing and Decimal/fixed-point precision are
legitimate alternatives this module does not provide.
"""

from __future__ import annotations

from quant_core.accounting.ledger import (
    apply_cash_adjustment,
    apply_dividend,
    apply_fill,
    apply_split,
    realized_pnl,
)
from quant_core.accounting.types import AccountState, Dividend, Fill, LedgerEntry, Position, Split
from quant_core.accounting.valuation import mark_to_market, portfolio_equity, unrealized_pnl

__all__ = [
    "AccountState",
    "Dividend",
    "Fill",
    "LedgerEntry",
    "Position",
    "Split",
    "apply_dividend",
    "apply_cash_adjustment",
    "apply_fill",
    "apply_split",
    "mark_to_market",
    "portfolio_equity",
    "realized_pnl",
    "unrealized_pnl",
]
