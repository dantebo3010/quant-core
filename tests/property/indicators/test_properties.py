"""Property tests for quant_core.indicators.

See docs/migration/technical-spec.md section 5.4: bounded, scale/shift
invariance, and NaN-warmup-length invariants that must hold regardless of
which random panel is fed in.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.indicators.channel import highest, lowest
from quant_core.indicators.moving import ema, ma
from quant_core.indicators.oscillator import cci, kdj, rsi, wr


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_rsi_bounded(series_factory, seed):
    s = series_factory(150, seed=seed)
    r = rsi(s, window=14).dropna()
    assert (r >= 0).all() and (r <= 100).all()


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_wr_bounded(ohlc_factory, seed):
    df = ohlc_factory(80, seed=seed)
    w = wr(df["high"], df["low"], df["close"]).dropna()
    assert (w >= -100).all() and (w <= 0).all()


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_kdj_k_and_d_bounded_reasonably(ohlc_factory, seed):
    # K/D are EWM-smoothed RSV in [0,100]; smoothing can't push outside range
    df = ohlc_factory(80, seed=seed)
    k, d, _ = kdj(df["high"], df["low"], df["close"])
    valid_k = k.dropna()
    valid_d = d.dropna()
    assert (valid_k >= 0).all() and (valid_k <= 100).all()
    assert (valid_d >= 0).all() and (valid_d <= 100).all()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_highest_ge_lowest(series_factory, seed):
    s = series_factory(80, seed=seed)
    hi = highest(s, window=10).dropna()
    lo = lowest(s, window=10).dropna()
    common = hi.index.intersection(lo.index)
    assert (hi.loc[common] >= lo.loc[common]).all()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_highest_monotonic_in_window(series_factory, seed):
    s = series_factory(80, seed=seed)
    small = highest(s, window=5).dropna()
    big = highest(s, window=20).dropna()
    common = small.index.intersection(big.index)
    assert (big.loc[common] >= small.loc[common]).all()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_ma_shift_invariance(series_factory, seed):
    """ma(x + c) == ma(x) + c for a constant shift c."""
    s = series_factory(60, seed=seed)
    c = 5.0
    lhs = ma(s + c, window=10).dropna()
    rhs = (ma(s, window=10) + c).dropna()
    np.testing.assert_allclose(lhs.to_numpy(), rhs.to_numpy(), rtol=1e-10)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_ema_shift_invariance(series_factory, seed):
    s = series_factory(60, seed=seed)
    c = -3.0
    lhs = ema(s + c, span=10).dropna()
    rhs = (ema(s, span=10) + c).dropna()
    np.testing.assert_allclose(lhs.to_numpy(), rhs.to_numpy(), rtol=1e-10)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_rsi_shift_invariance(series_factory, seed):
    """RSI depends only on price *changes*, so a constant additive shift
    to the whole series must not change it."""
    s = series_factory(80, seed=seed)
    lhs = rsi(s + 1000.0, window=14).dropna()
    rhs = rsi(s, window=14).dropna()
    np.testing.assert_allclose(lhs.to_numpy(), rhs.to_numpy(), rtol=1e-10, equal_nan=True)


@pytest.mark.parametrize("window", [1, 5, 14, 20])
def test_ma_first_window_minus_one_is_nan(series_factory, window):
    s = series_factory(60, seed=1)
    result = ma(s, window=window)
    assert result.iloc[: window - 1].isna().all()
    if window <= len(s):
        assert pd.notna(result.iloc[window - 1])


def test_cci_constant_series_always_nan():
    for value in (1.0, 100.0, -5.0):
        s = pd.Series([value] * 30)
        result = cci(s, s, s, window=14)
        assert result.dropna().empty
