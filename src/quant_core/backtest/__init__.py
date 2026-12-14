"""quant_core.backtest: pure vectorized weight-to-NAV backtesting and
equity-curve path reconciliation.

Event-driven ledger/folding loops live outside ``quant_core`` in upper-layer
execution frameworks; this module keeps only deterministic vectorized
return/NAV transforms and path comparison utilities.
"""

from __future__ import annotations

from quant_core.backtest.comparison import compare_paths, reconcile_vectorized_and_event_results
from quant_core.backtest.vectorized import backtest_weights, rebalance_backtest

__all__ = [
    "backtest_weights",
    "compare_paths",
    "rebalance_backtest",
    "reconcile_vectorized_and_event_results",
]
