"""Differential tests for the three OHLC range-based volatility estimators
against their published formulas (Parkinson 1980; Garman & Klass 1980;
Rogers & Satchell 1991), computed here via an explicit per-row Python loop
-- a mechanically independent path from quant_core's own vectorized
rolling-window implementation, not merely the same vectorized expression
retyped. No library (TA-Lib, pandas-ta, empyrical) implements any of these
three under any name, so a hand-derived formula oracle is what ADR-0006's
deterministic-Tier-1 bar asks for here; see docs/migration/catalog.yaml's
'manual' oracle label.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.indicators.volatility import (
    garman_klass_volatility,
    parkinson_volatility,
    rogers_satchell_volatility,
)

SEEDS = [1, 2, 3, 4, 5]


def _ohlc(seed: int, n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=n)))
    open_ = close * (1 + rng.normal(0.0, 0.002, size=n))
    spread = np.abs(rng.normal(0.0, 0.01, size=n)) + 1e-4
    high = np.maximum(open_, close) * (1 + spread)
    low = np.minimum(open_, close) * (1 - spread)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=dates)


def _rolling_mean_via_loop(values: np.ndarray, window: int) -> np.ndarray:
    """A rolling mean computed with an explicit loop, not pandas.rolling --
    an independent path from every estimator's own implementation, which
    uses `.rolling(window=window).mean()`.
    """
    n = len(values)
    out = np.full(n, np.nan)
    for i in range(window - 1, n):
        out[i] = sum(values[i - window + 1 : i + 1]) / window
    return out


@pytest.mark.parametrize("seed", SEEDS)
def test_parkinson_matches_published_formula(seed):
    df = _ohlc(seed)
    window = 20
    per_bar = [(np.log(df["high"].iloc[i] / df["low"].iloc[i])) ** 2 for i in range(len(df))]
    ref = np.sqrt(_rolling_mean_via_loop(np.array(per_bar), window) / (4.0 * np.log(2.0)))
    ours = parkinson_volatility(df["high"], df["low"], window=window, periods_per_year=None)
    np.testing.assert_allclose(ours.to_numpy(), ref, rtol=1e-10, atol=1e-12, equal_nan=True)

    # periods_per_year annualization is just `* sqrt(periods_per_year)`:
    annualized = parkinson_volatility(df["high"], df["low"], window=window, periods_per_year=252)
    np.testing.assert_allclose(
        annualized.to_numpy(), ref * np.sqrt(252), rtol=1e-10, atol=1e-12, equal_nan=True
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_garman_klass_matches_published_formula(seed):
    df = _ohlc(seed)
    window = 20
    per_bar = []
    for i in range(len(df)):
        o, h, low_, c = (df[k].iloc[i] for k in ("open", "high", "low", "close"))
        log_hl_sq = np.log(h / low_) ** 2
        log_co_sq = np.log(c / o) ** 2
        per_bar.append(0.5 * log_hl_sq - (2.0 * np.log(2.0) - 1.0) * log_co_sq)
    means = _rolling_mean_via_loop(np.array(per_bar), window)
    ref = np.sqrt(np.maximum(means, 0.0))
    ours = garman_klass_volatility(
        df["open"], df["high"], df["low"], df["close"], window=window, periods_per_year=None
    )
    np.testing.assert_allclose(ours.to_numpy(), ref, rtol=1e-10, atol=1e-12, equal_nan=True)


@pytest.mark.parametrize("seed", SEEDS)
def test_rogers_satchell_matches_published_formula(seed):
    df = _ohlc(seed)
    window = 20
    per_bar = []
    for i in range(len(df)):
        o, h, low_, c = (df[k].iloc[i] for k in ("open", "high", "low", "close"))
        per_bar.append(np.log(h / c) * np.log(h / o) + np.log(low_ / c) * np.log(low_ / o))
    means = _rolling_mean_via_loop(np.array(per_bar), window)
    ref = np.sqrt(np.maximum(means, 0.0))
    ours = rogers_satchell_volatility(
        df["open"], df["high"], df["low"], df["close"], window=window, periods_per_year=None
    )
    np.testing.assert_allclose(ours.to_numpy(), ref, rtol=1e-10, atol=1e-12, equal_nan=True)
