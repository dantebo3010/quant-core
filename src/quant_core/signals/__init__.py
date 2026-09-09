"""quant_core.signals: direction, entry/exit, and target-strength
expressions derived from indicators, factors, or predictions.

See docs/domains/04-signals.md and Batch 18's CHANGELOG.md entry: this
module (like accounting, backtest, market_rules) is Tier 2 under
ADR-0004/ADR-0006 (semantic conventions with no single correct answer),
admitted here without the two-real-consumer evidence those ADRs normally
require -- an explicit, acknowledged exception, not a silent departure.
Every ambiguous choice (tie policy, holding-conflict priority, NaN
handling, etc.) is called out in its own function's docstring.
"""

from __future__ import annotations

from quant_core._results import AlphaOutput
from quant_core.signals.alpha import combine_alpha_outputs
from quant_core.signals.combination import combine_signals
from quant_core.signals.crossover import cross_above, cross_below
from quant_core.signals.holding import debounce_signal, hold_signal
from quant_core.signals.ranking import long_short_quantiles, top_k_signal
from quant_core.signals.threshold import threshold_signal

__all__ = [
    "AlphaOutput",
    "combine_alpha_outputs",
    "combine_signals",
    "cross_above",
    "cross_below",
    "debounce_signal",
    "hold_signal",
    "long_short_quantiles",
    "threshold_signal",
    "top_k_signal",
]
