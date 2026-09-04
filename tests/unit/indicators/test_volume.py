from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.indicators.volume import cmf, force_index, mfi, obv, vol_ratio, vwma


def test_obv_rejects_negative_volume():
    close = pd.Series([1.0, 2.0])
    volume = pd.Series([-1.0, 2.0])
    with pytest.raises(ValueError):
        obv(close, volume)


def test_obv_hand_computed():
    close = pd.Series([10.0, 11.0, 10.5, 11.5])
    volume = pd.Series([100.0, 100.0, 100.0, 100.0])
    result = obv(close, volume)
    # day0: direction 0 -> obv=0; day1: +100 -> 100; day2: -100 -> 0; day3: +100 -> 100
    np.testing.assert_allclose(result.to_numpy(), [0.0, 100.0, 0.0, 100.0])


def test_obv_all_nan_input_is_nan():
    close = pd.Series([np.nan, np.nan])
    volume = pd.Series([1.0, 2.0])
    result = obv(close, volume)
    assert result.isna().all()


def test_vwma_zero_volume_window_is_nan():
    close = pd.Series([10.0, 11.0])
    volume = pd.Series([0.0, 0.0])
    result = vwma(close, volume, window=2)
    assert pd.isna(result.iloc[-1])


def test_mfi_bounded_0_100(ohlc_factory):
    df = ohlc_factory(60, seed=1)
    result = mfi(df["high"], df["low"], df["close"], df["volume"]).dropna()
    assert (result >= 0).all() and (result <= 100).all()


def test_force_index_rejects_negative_volume():
    close = pd.Series([1.0, 2.0])
    volume = pd.Series([-1.0, 2.0])
    with pytest.raises(ValueError):
        force_index(close, volume)


def test_cmf_flat_high_low_is_nan():
    idx = pd.bdate_range("2024-01-02", periods=10)
    flat = pd.Series([10.0] * 10, index=idx)
    volume = pd.Series([100.0] * 10, index=idx)
    result = cmf(flat, flat, flat, volume, window=5)
    assert result.dropna().empty


def test_volume_functions_do_not_mutate_input(ohlc_factory):
    df = ohlc_factory(60, seed=2)
    before = df.copy()
    obv(df["close"], df["volume"])
    vwma(df["close"], df["volume"])
    mfi(df["high"], df["low"], df["close"], df["volume"])
    cmf(df["high"], df["low"], df["close"], df["volume"])
    force_index(df["close"], df["volume"])
    vol_ratio(df["volume"])
    pd.testing.assert_frame_equal(df, before)
