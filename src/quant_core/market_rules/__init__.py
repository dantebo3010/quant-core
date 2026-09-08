"""quant_core.market_rules: exchange-imposed tradability judgments --
given prices, limits, volume, holding time, and lot/session rules, whether
and how much of an asset can trade.

See ADR-0005 (docs/decisions/0005-market-rules-module.md) and
docs/domains/11-market-rules.md. Like signals, accounting, and backtest,
this is admitted here without the two-real-consumer evidence ADR-0004
normally requires for semantic conventions -- an explicit exception (see
Batch 18's CHANGELOG.md entry), not a silent departure. ``tradability.py``
was compared against two of the three implementations ADR-0005 names
(``analysis_v2``, ``short-alpha-admission``); the third (``jk2bt``) is a
public but currently-empty repository, confirmed directly rather than
assumed.
"""

from __future__ import annotations

from quant_core.market_rules.sessions import in_session, session_of
from quant_core.market_rules.settlement import sellable_quantity, settlement_date
from quant_core.market_rules.sizing import meets_minimum, round_to_lot
from quant_core.market_rules.tradability import is_buyable, is_sellable, tradable_mask

__all__ = [
    "in_session",
    "is_buyable",
    "is_sellable",
    "meets_minimum",
    "round_to_lot",
    "sellable_quantity",
    "session_of",
    "settlement_date",
    "tradable_mask",
]
