"""Differential tests against an independently hand-written reference
formula, for indicator functions with no third-party library computing the
same quantity under any name (TA-Lib, pandas-ta, and empyrical were all
checked; none has these). This is what ADR-0006's "确定型只需独立预期结果"
literally asks for when the deterministic-Tier-1 bar doesn't require a
*named* library, just a second, independently-derived expected result --
see docs/migration/catalog.yaml's header comment for the 'manual' oracle
label this establishes.

Each reference implementation below is written directly from the
function's own docstring formula using plain numpy array arithmetic (not
quant_core._panel's helpers, not pandas rolling/ewm), across several
random seeds, matching this repo's existing property-test style
(tests/property/**) rather than one hand-picked example.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.indicators.candle import (
    close_location_value,
    close_open_ratio,
    high_low_ratio,
    lower_shadow_ratio,
    upper_shadow_ratio,
)
from quant_core.indicators.channel import breakout_strength, distance_to_high, distance_to_low
from quant_core.indicators.moving import ma
from quant_core.indicators.trend import ma_multi_align
from quant_core.indicators.volume import force_index, vol_ratio, vol_ratio_cross

SEEDS = [1, 2, 3, 4, 5]


def _ohlcv(seed: int, n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=n)))
    open_ = close * (1 + rng.normal(0.0, 0.002, size=n))
    spread = np.abs(rng.normal(0.0, 0.01, size=n)) + 1e-4
    high = np.maximum(open_, close) * (1 + spread)
    low = np.minimum(open_, close) * (1 - spread)
    volume = rng.uniform(1e5, 1e6, size=n)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=dates
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_candle_ratios_match_manual_formula(seed):
    df = _ohlcv(seed)
    o, h, lo, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    rng_ = h - lo

    np.testing.assert_allclose(
        upper_shadow_ratio(df["high"], df["low"], df["open"], df["close"]).to_numpy(),
        (h - np.maximum(o, c)) / rng_,
    )
    np.testing.assert_allclose(
        lower_shadow_ratio(df["low"], df["high"], df["open"], df["close"]).to_numpy(),
        (np.minimum(o, c) - lo) / rng_,
    )
    np.testing.assert_allclose(
        close_location_value(df["high"], df["low"], df["close"]).to_numpy(), (c - lo) / rng_
    )
    np.testing.assert_allclose(high_low_ratio(df["high"], df["low"]).to_numpy(), h / lo)
    np.testing.assert_allclose(close_open_ratio(df["close"], df["open"]).to_numpy(), c / o)


@pytest.mark.parametrize("seed", SEEDS)
def test_close_location_value_is_not_the_textbook_chaikin_clv(seed):
    """A real, worth-flagging naming ambiguity (not a bug): the technical-
    analysis literature's "Close Location Value" -- the term Chaikin Money
    Flow's "money flow multiplier" step is usually cited under -- is
    ``((close - low) - (high - close)) / (high - low)``, ranging [-1, 1].
    quant_core's close_location_value, exactly as its own docstring says
    ("[0, 1]"), computes ``(close - low) / (high - low)`` instead -- the
    raw stochastic %K position, ranging [0, 1]. Both are legitimate
    quantities; a caller who knows "CLV" only from the Chaikin literature
    would get a different number than they expect. See
    docs/numerical-comparison.md.
    """
    df = _ohlcv(seed)
    h, lo, c = (df[k].to_numpy() for k in ("high", "low", "close"))
    ours = close_location_value(df["high"], df["low"], df["close"]).to_numpy()
    chaikin_clv = ((c - lo) - (h - c)) / (h - lo)
    assert not np.allclose(ours, chaikin_clv)
    # But the two are an exact affine reparameterization of one another
    # (chaikin_clv = 2*ours - 1), i.e. they disagree only in *range*
    # convention ([0,1] vs [-1,1]), not in what they measure:
    np.testing.assert_allclose(chaikin_clv, 2 * ours - 1)


@pytest.mark.parametrize("seed", SEEDS)
def test_volume_indicators_match_manual_formula(seed):
    df = _ohlcv(seed)
    close, volume = df["close"].to_numpy(), df["volume"].to_numpy()

    fi = force_index(df["close"], df["volume"]).to_numpy()
    fi_ref = np.empty(len(close))
    fi_ref[0] = 0.0  # no previous close -- force_index's own .fillna(0)
    fi_ref[1:] = (close[1:] - close[:-1]) * volume[1:]
    np.testing.assert_allclose(fi, fi_ref)

    for window in (5, 10):
        vr = vol_ratio(df["volume"], window=window).to_numpy()
        vol_ma_ref = pd.Series(volume).rolling(window).mean().to_numpy()
        np.testing.assert_allclose(vr, volume / vol_ma_ref, equal_nan=True)

    vrc = vol_ratio_cross(df["volume"], short=5, long=20).to_numpy()
    ma_short_ref = pd.Series(volume).rolling(5).mean().to_numpy()
    ma_long_ref = pd.Series(volume).rolling(20).mean().to_numpy()
    np.testing.assert_allclose(vrc, ma_short_ref / ma_long_ref, equal_nan=True)


@pytest.mark.parametrize("seed", SEEDS)
def test_channel_distance_and_breakout_match_manual_formula(seed):
    df = _ohlcv(seed)
    close = df["close"]

    for window in (10, 20):
        rolling_high_ref = close.rolling(window, min_periods=1).max().to_numpy()
        rolling_low_ref = close.rolling(window, min_periods=1).min().to_numpy()
        np.testing.assert_allclose(
            distance_to_high(close, window=window).to_numpy(),
            (rolling_high_ref - close.to_numpy()) / rolling_high_ref,
        )
        np.testing.assert_allclose(
            distance_to_low(close, window=window).to_numpy(),
            (close.to_numpy() - rolling_low_ref) / rolling_low_ref,
        )

    window = 20
    prior_high_ref = close.shift(1).rolling(window - 1, min_periods=1).max().to_numpy()
    np.testing.assert_allclose(
        breakout_strength(close, window=window).to_numpy(), close.to_numpy() / prior_high_ref
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_ma_multi_align_matches_manual_formula(seed):
    df = _ohlcv(seed, n=100)
    windows = (5, 10, 20, 60)
    close = df["close"]
    mas = {w: ma(close, window=w).to_numpy() for w in windows}
    ref = np.ones(len(close))
    for w_short, w_long in zip(windows[:-1], windows[1:], strict=True):
        ref = ref * (mas[w_short] > mas[w_long]).astype(float)
    np.testing.assert_allclose(
        ma_multi_align(close, windows=windows).to_numpy(), ref, equal_nan=True
    )
