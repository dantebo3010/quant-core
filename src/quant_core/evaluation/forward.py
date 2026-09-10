"""Forward-return calculations with explicit entry timing."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core._validate import (
    require_finite,
    require_non_empty,
    require_positive,
    require_positive_integer,
)


def forward_returns(
    prices: pd.Series | pd.DataFrame,
    periods: int,
    *,
    entry_shift: int = 1,
) -> pd.Series | pd.DataFrame:
    """Return from the entry observation to a future exit observation.

    ``entry_shift`` is measured from the current decision row.  With the
    default ``entry_shift=1`` and ``periods=1``, the result at ``t`` is
    ``price[t+2] / price[t+1] - 1``: the signal is formed at ``t``, enters
    at the next observation, and holds for one observation.  NaNs naturally
    remain at the tail where an exit is unavailable.
    """
    if not isinstance(prices, (pd.Series, pd.DataFrame)):
        raise TypeError("prices must be a pandas Series or DataFrame")
    require_non_empty(prices, name="forward_returns: prices")
    require_positive_integer(periods, name="forward_returns: periods")
    if isinstance(entry_shift, bool) or not isinstance(
        entry_shift, (int, float, np.integer, np.floating)
    ):
        raise TypeError(
            f"forward_returns: entry_shift must be an integer, got {type(entry_shift).__name__}"
        )
    if not np.isfinite(entry_shift) or float(entry_shift) != int(entry_shift) or entry_shift < 0:
        raise ValueError(
            f"forward_returns: entry_shift must be a non-negative integer, got {entry_shift!r}"
        )
    require_finite(prices.to_numpy(), name="forward_returns: prices")
    require_positive(prices.to_numpy(), name="forward_returns: prices")
    entry = prices.shift(-entry_shift)
    exit_ = prices.shift(-(entry_shift + periods))
    return exit_.div(entry) - 1.0
