"""quant_core.portfolio: portfolio weight allocation.
See docs/migration/inventory.md section 3, B6 (heuristics) and B17
(solver-based optimizers and diagnostics).
"""

from __future__ import annotations

from quant_core.portfolio.diagnostics import WeightValidationResult, validate_weights
from quant_core.portfolio.optimization import (
    maximum_sharpe_weights,
    mean_variance_weights,
    minimum_variance_weights,
    risk_budget_weights,
    tracking_error_weights,
)
from quant_core.portfolio.weights import equal_weight, inverse_volatility_weights

__all__ = [
    "WeightValidationResult",
    "equal_weight",
    "inverse_volatility_weights",
    "maximum_sharpe_weights",
    "mean_variance_weights",
    "minimum_variance_weights",
    "risk_budget_weights",
    "tracking_error_weights",
    "validate_weights",
]
