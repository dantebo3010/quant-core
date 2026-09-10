"""Volatility estimators.

periods_per_year has no default: the original source hardcoded 252 across
nine call sites (see docs/migration/inventory.md section 3, B2). Callers
must pass it explicitly.
"""

from __future__ import annotations

import numpy as np

from quant_core._panel import elementwise_max, reduce_any
from quant_core._typing import Panel
from quant_core._validate import require_aligned


def true_range(high: Panel, low: Panel, close: Panel) -> Panel:
    """True range: max(high-low, |high-prev_close|, |low-prev_close|)."""
    require_aligned(high, low, close, names=("high", "low", "close"))
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    return elementwise_max(tr1, tr2, tr3)


def atr(high: Panel, low: Panel, close: Panel, *, window: int = 14) -> Panel:
    """Average True Range, Wilder smoothing.

    First valid value is a simple mean of the first ``window`` true ranges;
    subsequent values follow Wilder's ``alpha = 1/window`` recursion.
    """
    if window <= 0:
        raise ValueError("atr: window must be positive")
    tr = true_range(high, low, close)
    alpha = 1.0 / window
    tr_mod = tr.copy()
    tr_mod.iloc[: window - 1] = np.nan
    if len(tr) >= window:
        tr_mod.iloc[window - 1] = tr.iloc[:window].mean()
    atr_val = tr_mod.ewm(alpha=alpha, adjust=False, min_periods=1).mean()
    atr_val.iloc[: window - 1] = np.nan
    return atr_val


def atr_norm(high: Panel, low: Panel, close: Panel, *, window: int = 14) -> Panel:
    """ATR normalized by close price, clipped to [0, 1].

    Note: the source project also multiplies a related quantity by
    sqrt(252) elsewhere; that annualization is mathematically dubious for a
    ratio like this one and is intentionally NOT reproduced here. See
    docs/migration/technical-spec.md section 5.1.
    """
    atr_val = atr(high, low, close, window=window)
    return (
        (atr_val / close.replace(0, np.nan))
        .clip(lower=0, upper=1)
        .replace([np.inf, -np.inf], np.nan)
    )


def parkinson_volatility(
    high: Panel, low: Panel, *, window: int = 20, periods_per_year: float | None
) -> Panel:
    """Parkinson high-low range volatility estimator.

    Parameters
    ----------
    periods_per_year : float | None
        Multiply the result by sqrt(periods_per_year) to annualize; pass
        None for the unannualized per-period estimate.
    """
    require_aligned(high, low, names=("high", "low"))
    if reduce_any(high < low):
        raise ValueError("parkinson_volatility: high < low detected, invalid OHLC data")
    hl_ratio = (high / low.replace(0, np.nan)).clip(lower=1e-10)
    log_hl = np.log(hl_ratio) ** 2
    result = np.sqrt(log_hl.rolling(window=window).mean() / (4 * np.log(2)))
    if periods_per_year is not None:
        result = result * np.sqrt(periods_per_year)
    return result


def garman_klass_volatility(
    open_: Panel,
    high: Panel,
    low: Panel,
    close: Panel,
    *,
    window: int = 20,
    periods_per_year: float | None,
) -> Panel:
    """Garman-Klass OHLC volatility estimator."""
    require_aligned(open_, high, low, close, names=("open_", "high", "low", "close"))
    if reduce_any(high < low):
        raise ValueError("garman_klass_volatility: high < low detected, invalid OHLC data")
    hl_ratio = (high / low.replace(0, np.nan)).clip(lower=1e-10)
    co_ratio = (close / open_.replace(0, np.nan)).clip(lower=1e-10)
    log_hl = np.log(hl_ratio) ** 2
    log_co = np.log(co_ratio) ** 2
    gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
    gk_mean = np.maximum(gk.rolling(window=window).mean(), 0)
    result = np.sqrt(gk_mean)
    if periods_per_year is not None:
        result = result * np.sqrt(periods_per_year)
    return result


def rogers_satchell_volatility(
    open_: Panel,
    high: Panel,
    low: Panel,
    close: Panel,
    *,
    window: int = 20,
    periods_per_year: float | None,
) -> Panel:
    """Rogers-Satchell drift-independent volatility estimator."""
    require_aligned(open_, high, low, close, names=("open_", "high", "low", "close"))
    if reduce_any(high < low):
        raise ValueError("rogers_satchell_volatility: high < low detected, invalid OHLC data")
    safe = 1e-12
    h_div_c = (high / close.replace(0, np.nan)).clip(lower=safe)
    h_div_o = (high / open_.replace(0, np.nan)).clip(lower=safe)
    l_div_c = (low / close.replace(0, np.nan)).clip(lower=safe)
    l_div_o = (low / open_.replace(0, np.nan)).clip(lower=safe)
    rs = np.log(h_div_c) * np.log(h_div_o) + np.log(l_div_c) * np.log(l_div_o)
    rs_mean = np.maximum(rs.rolling(window=window).mean(), 0)
    result = np.sqrt(rs_mean)
    if periods_per_year is not None:
        result = result * np.sqrt(periods_per_year)
    return result
