"""quant_core.backtest: reference composition of this package's other
components into a backtest, using historical inputs in explicit time
order. A thin combination layer, not a Runtime -- see
docs/domains/10-backtest.md.

Admitted here (like signals, accounting, market_rules) without the
two-real-consumer evidence ADR-0004 normally requires for semantic
conventions -- an acknowledged exception, see Batch 18's CHANGELOG.md
entry. ``fold_events`` and ``compare_paths``/``reconcile_vectorized_and_event_results``
are the deterministic, convention-free half; ``backtest_weights``/
``rebalance_backtest`` make one concrete choice (``lag=1`` no-lookahead
default, one-way turnover convention) documented in their own docstrings.
"""

from __future__ import annotations

from quant_core.backtest.comparison import compare_paths, reconcile_vectorized_and_event_results
from quant_core.backtest.folding import fold_events
from quant_core.backtest.vectorized import backtest_weights, rebalance_backtest

__all__ = [
    "backtest_weights",
    "compare_paths",
    "fold_events",
    "rebalance_backtest",
    "reconcile_vectorized_and_event_results",
]
