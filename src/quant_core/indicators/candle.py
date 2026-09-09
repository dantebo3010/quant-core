"""Candlestick shape ratios."""

from __future__ import annotations

import numpy as np

from quant_core._panel import elementwise_max, elementwise_min
from quant_core._typing import Panel
from quant_core._validate import require_aligned


def body_ratio(open_: Panel, high: Panel, low: Panel, close: Panel) -> Panel:
    """(close - open) / (high - low)."""
    require_aligned(open_, high, low, close, names=("open_", "high", "low", "close"))
    return (close - open_) / (high - low).replace(0, np.nan)


def upper_shadow_ratio(high: Panel, low: Panel, open_: Panel, close: Panel) -> Panel:
    """Upper shadow as a fraction of the full range."""
    require_aligned(high, low, open_, close, names=("high", "low", "open_", "close"))
    body_high = elementwise_max(open_, close)
    return (high - body_high) / (high - low).replace(0, np.nan)


def lower_shadow_ratio(low: Panel, high: Panel, open_: Panel, close: Panel) -> Panel:
    """Lower shadow as a fraction of the full range."""
    require_aligned(low, high, open_, close, names=("low", "high", "open_", "close"))
    body_low = elementwise_min(open_, close)
    return (body_low - low) / (high - low).replace(0, np.nan)


def close_location_value(high: Panel, low: Panel, close: Panel) -> Panel:
    """Where close sits within [low, high], in [0, 1]."""
    require_aligned(high, low, close, names=("high", "low", "close"))
    return (close - low) / (high - low).replace(0, np.nan)


def high_low_ratio(high: Panel, low: Panel) -> Panel:
    """high / low."""
    require_aligned(high, low, names=("high", "low"))
    return high / low.replace(0, np.nan)


def close_open_ratio(close: Panel, open_: Panel) -> Panel:
    """close / open."""
    require_aligned(close, open_, names=("close", "open_"))
    return close / open_.replace(0, np.nan)
