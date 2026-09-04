"""quant_core.portfolio: portfolio weight allocation heuristics.
See docs/migration/inventory.md section 3, B6.
"""

from __future__ import annotations

from quant_core.portfolio.weights import equal_weight, inverse_volatility_weights

__all__ = [
    "equal_weight",
    "inverse_volatility_weights",
]
