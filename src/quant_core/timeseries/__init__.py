"""quant_core.timeseries: point-in-time panel primitives, trading-session
calendar arithmetic, and dynamic-universe/corporate-action adjustment.
See docs/migration/inventory.md section 3, B9 and Batch 19.
"""

from __future__ import annotations

from quant_core.timeseries.calendar import shift_sessions
from quant_core.timeseries.pit import (
    mask_before_disclosure,
    survivorship_summary,
    trading_days_since_first_seen,
)
from quant_core.timeseries.universe import (
    adjust_for_dividends,
    adjust_for_splits,
    delisting_return,
    dynamic_universe_mask,
)
from quant_core.timeseries.validate import (
    date_range_mask,
    duplicate_key_mask,
    field_discrepancy,
    null_key_mask,
    null_ratio,
    unit_sanity_mask,
    validate_ohlc,
)

__all__ = [
    "adjust_for_dividends",
    "adjust_for_splits",
    "date_range_mask",
    "delisting_return",
    "duplicate_key_mask",
    "dynamic_universe_mask",
    "field_discrepancy",
    "mask_before_disclosure",
    "null_key_mask",
    "null_ratio",
    "shift_sessions",
    "survivorship_summary",
    "trading_days_since_first_seen",
    "unit_sanity_mask",
    "validate_ohlc",
]
