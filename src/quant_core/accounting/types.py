"""Value objects for quant_core.accounting.

This module makes the choices docs/domains/09-accounting.md explicitly
left open, without the two-real-consumer evidence ADR-0004 normally
requires (see the package docstring and Batch 18's CHANGELOG.md entry
for why):

- **Costing method: average cost**, not FIFO. Simpler (one running
  average per position, no per-lot queue) and the more common baseline
  for portfolio-level (not tax-lot-level) accounting. FIFO is a
  legitimate alternative this module does not provide; a consumer that
  needs it is real evidence to revisit this choice.
- **Numeric type: plain ``float``**, matching every other numeric type in
  this package (no ``Decimal`` anywhere else in quant_core). The domain
  doc is explicit that this is a real choice with real precision
  consequences, not a default to take lightly -- a caller with strict
  decimal-accuracy requirements (e.g. regulatory reporting) should
  convert at the boundary, not assume float round-trips are exact.
- **Signed quantity for position direction**: positive ``quantity`` is a
  long position, negative is short. There is no separate "side" field.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType


@dataclass(frozen=True)
class Position:
    """One symbol's holding: signed quantity and its average cost basis.

    ``avg_cost`` is meaningless (and never read) when ``quantity == 0``.
    """

    quantity: float
    avg_cost: float


@dataclass(frozen=True)
class AccountState:
    """Cash plus a mapping of symbol -> :class:`Position`.

    Immutable: every transition function in :mod:`quant_core.accounting.ledger`
    returns a *new* ``AccountState``, never mutates this one. ``positions``
    is wrapped in ``MappingProxyType`` at construction so accidental
    in-place mutation raises immediately rather than silently corrupting
    shared state.

    ``str`` keys are the caller's own stable identifiers -- this module
    does not interpret or normalize them (docs/domains/09-accounting.md:
    "str 键是调用方传入的、不解释语义的稳定标识").
    """

    cash: float
    positions: MappingProxyType

    def __post_init__(self) -> None:
        if not isinstance(self.positions, MappingProxyType):
            object.__setattr__(self, "positions", MappingProxyType(dict(self.positions)))


@dataclass(frozen=True)
class Fill:
    """A single trade fill. ``quantity`` is signed: positive = buy,
    negative = sell (the same convention as
    :func:`quant_core.execution.fills.fill_at_price`'s output).

    ``price`` must be strictly positive -- unlike ``quantity``, a fill
    price has no sign convention to carry, so a non-positive value is
    always a caller error, not a valid (if unusual) input.
    """

    symbol: str
    quantity: float
    price: float

    def __post_init__(self) -> None:
        if self.price <= 0:
            raise ValueError(f"Fill.price must be positive, got {self.price!r}")


@dataclass(frozen=True)
class Dividend:
    """A per-share cash dividend event."""

    symbol: str
    amount_per_share: float


@dataclass(frozen=True)
class Split:
    """A stock split/consolidation. ``ratio`` is new-shares-per-old-share
    (``2.0`` for a 2-for-1 split, ``0.5`` for a 1-for-2 reverse split).
    """

    symbol: str
    ratio: float


@dataclass(frozen=True)
class LedgerEntry:
    """What one transition changed: the cash impact and any P&L realized
    by it. Both are ``0.0`` for an event with no such effect (e.g. a
    split has ``cash_delta=0, realized_pnl=0`` since it conserves value
    by construction).
    """

    cash_delta: float
    realized_pnl: float = field(default=0.0)
