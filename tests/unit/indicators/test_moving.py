from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.indicators.moving import ema, kama, ma, sma, wma


def test_ma_hand_computed():
    s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    result = ma(s, window=3)
    expected = pd.Series([np.nan, np.nan, 2.0, 3.0, 4.0])
    pd.testing.assert_series_equal(result, expected)


def test_ma_rejects_window_below_one():
    with pytest.raises(ValueError):
        ma(pd.Series([1.0, 2.0]), window=0)


def test_sma_is_alias_of_ma():
    s = pd.Series(np.arange(10, dtype=float))
    pd.testing.assert_series_equal(sma(s, window=4), ma(s, window=4))


def test_ema_hand_computed_span_2():
    # alpha = 2/(2+1) = 2/3
    s = pd.Series([1.0, 2.0, 3.0])
    result = ema(s, span=2)
    e0 = 1.0
    e1 = (2.0 - e0) * (2 / 3) + e0
    e2 = (3.0 - e1) * (2 / 3) + e1
    np.testing.assert_allclose(result.to_numpy(), [e0, e1, e2])


def test_ema_rejects_span_below_one():
    with pytest.raises(ValueError):
        ema(pd.Series([1.0]), span=0)


def test_wma_hand_computed():
    s = pd.Series([1.0, 2.0, 3.0])
    result = wma(s, window=3)
    # weights 1,2,3 -> (1*1+2*2+3*3)/6 = 14/6
    assert result.iloc[-1] == pytest.approx(14 / 6)


def test_kama_short_series_returns_all_nan():
    s = pd.Series([1.0, 2.0, 3.0])
    result = kama(s, window=10)
    assert result.isna().all()


def test_kama_constant_series_tracks_price():
    s = pd.Series([10.0] * 30)
    result = kama(s, window=10)
    valid = result.dropna()
    np.testing.assert_allclose(valid.to_numpy(), 10.0)


def test_moving_functions_do_not_mutate_input(series_factory):
    s = series_factory(50, seed=1)
    original = s.copy()
    ma(s, window=5)
    ema(s, span=5)
    wma(s, window=5)
    kama(s, window=5)
    pd.testing.assert_series_equal(s, original)


def test_moving_functions_handle_nan_holes(series_factory):
    s = series_factory(50, seed=1, holes=True)
    # must not raise
    ma(s, window=5)
    ema(s, span=5)
    kama(s, window=5)
