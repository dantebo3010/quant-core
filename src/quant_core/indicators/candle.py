"""Candlestick shape ratios."""

from __future__ import annotations

import numpy as np
import pandas as pd


def body_ratio(open_: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """(close - open) / (high - low)."""
    return (close - open_) / (high - low).replace(0, np.nan)


def upper_shadow_ratio(
    high: pd.Series, low: pd.Series, open_: pd.Series, close: pd.Series
) -> pd.Series:
    """Upper shadow as a fraction of the full range."""
    body_high = pd.concat([open_, close], axis=1).max(axis=1)
    return (high - body_high) / (high - low).replace(0, np.nan)


def lower_shadow_ratio(
    low: pd.Series, high: pd.Series, open_: pd.Series, close: pd.Series
) -> pd.Series:
    """Lower shadow as a fraction of the full range."""
    body_low = pd.concat([open_, close], axis=1).min(axis=1)
    return (body_low - low) / (high - low).replace(0, np.nan)


def close_location_value(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """Where close sits within [low, high], in [0, 1]."""
    return (close - low) / (high - low).replace(0, np.nan)


def high_low_ratio(high: pd.Series, low: pd.Series) -> pd.Series:
    """high / low."""
    return high / low.replace(0, np.nan)


def close_open_ratio(close: pd.Series, open_: pd.Series) -> pd.Series:
    """close / open."""
    return close / open_.replace(0, np.nan)
