"""Forward-return calculations with explicit entry timing."""

from __future__ import annotations

import pandas as pd

from quant_core._validate import require_dataframe, require_series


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
    if isinstance(prices, pd.Series):
        require_series(prices, "prices")
    else:
        require_dataframe(prices, "prices")
    if periods <= 0:
        raise ValueError("periods must be positive")
    if entry_shift < 0:
        raise ValueError("entry_shift must be non-negative")
    entry = prices.shift(-entry_shift)
    exit_ = prices.shift(-(entry_shift + periods))
    return exit_.div(entry) - 1.0
