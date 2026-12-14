"""Regression fixtures for the Wilder-smoothing primitives, pinned to real
TA-Lib output on a small deterministic OHLC array (talib==0.8.0). These
values were captured directly from the TA-Lib C library, not derived from
documentation -- see quant_core/indicators/wilder.py's module docstring for
the two seeding conventions this distinguishes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.indicators.wilder import ema_seeded, wilder_mean_smooth, wilder_sum_smooth

_HIGH = [10, 11, 10.5, 12, 11.5, 13, 12.5, 14, 13.5, 15, 14.5, 16, 15.5, 17, 16.5, 18]
_LOW = [9, 9.5, 9.2, 10, 10.2, 11, 10.8, 12, 11.8, 13, 12.8, 14, 13.8, 15, 14.8, 16]
_CLOSE = [
    9.5,
    10.35,
    9.75,
    11.2,
    10.65,
    12.1,
    11.55,
    13.2,
    12.450000000000001,
    14.1,
    13.55,
    15.2,
    14.450000000000001,
    16.1,
    15.55,
    17.2,
]

# talib.PLUS_DM(high, low, timeperiod=5)
_TALIB_PLUS_DM_5 = [
    np.nan,
    np.nan,
    np.nan,
    np.nan,
    2.5,
    3.5,
    2.8,
    3.7399999999999998,
    2.992,
    3.8936,
    3.1148800000000003,
    3.9919040000000003,
    3.1935232000000005,
    4.05481856,
    3.2438548480000002,
    4.0950838784000005,
]
# talib.CMO(close, timeperiod=5)
_TALIB_CMO_5 = [
    np.nan,
    np.nan,
    np.nan,
    np.nan,
    np.nan,
    53.061224489795954,
    34.228187919463146,
    54.994259471871445,
    31.418836699927038,
    51.645146068379766,
    35.049521341453755,
    53.94855571475573,
    32.10756739002875,
    51.16172261362725,
    35.33577572681321,
    53.56609720137263,
]
# talib.EMA(close, timeperiod=5)
_TALIB_EMA_5 = [
    np.nan,
    np.nan,
    np.nan,
    np.nan,
    10.29,
    10.893333333333333,
    11.112222222222222,
    11.808148148148147,
    12.022098765432098,
    12.714732510288066,
    12.99315500685871,
    13.728770004572473,
    13.969180003048315,
    14.679453335365544,
    14.969635556910363,
    15.713090371273575,
]


def _plus_dm_raw(high: pd.Series, low: pd.Series) -> pd.Series:
    up = high.diff()
    down = -low.diff()
    plus = up.where((up > down) & (up > 0), 0.0)
    plus.iloc[0] = np.nan
    return plus


def test_wilder_sum_smooth_matches_talib_plus_dm():
    high = pd.Series(_HIGH)
    low = pd.Series(_LOW)
    result = wilder_sum_smooth(_plus_dm_raw(high, low), window=5, skip=1)
    np.testing.assert_allclose(result.to_numpy(), _TALIB_PLUS_DM_5, equal_nan=True)


def test_wilder_mean_smooth_matches_talib_cmo():
    close = pd.Series(_CLOSE)
    delta = close.diff()
    up = delta.clip(lower=0.0)
    down = -delta.clip(upper=0.0)
    avg_up = wilder_mean_smooth(up, window=5, skip=1)
    avg_down = wilder_mean_smooth(down, window=5, skip=1)
    total = (avg_up + avg_down).mask((avg_up + avg_down) == 0)
    cmo = 100 * (avg_up - avg_down) / total
    np.testing.assert_allclose(cmo.to_numpy(), _TALIB_CMO_5, equal_nan=True)


def test_ema_seeded_matches_talib_ema():
    close = pd.Series(_CLOSE)
    result = ema_seeded(close, window=5)
    np.testing.assert_allclose(result.to_numpy(), _TALIB_EMA_5, equal_nan=True)


def test_wilder_functions_are_axis_polymorphic():
    """f(panel)[col] == f(panel[col]) for every column."""
    close = pd.Series(_CLOSE)
    panel = pd.DataFrame({"AAA": close, "BBB": close * 2.0})
    ema_panel = ema_seeded(panel, window=5)
    np.testing.assert_allclose(
        ema_panel["AAA"].to_numpy(), ema_seeded(close, window=5).to_numpy(), equal_nan=True
    )
    np.testing.assert_allclose(
        ema_panel["BBB"].to_numpy(), ema_seeded(close * 2.0, window=5).to_numpy(), equal_nan=True
    )

    delta = close.diff()
    up = delta.clip(lower=0.0)
    up_panel = pd.DataFrame({"AAA": up, "BBB": up * 3.0})
    smoothed_panel = wilder_mean_smooth(up_panel, window=5, skip=1)
    np.testing.assert_allclose(
        smoothed_panel["AAA"].to_numpy(),
        wilder_mean_smooth(up, window=5, skip=1).to_numpy(),
        equal_nan=True,
    )


def test_wilder_smooth_rejects_bad_window():
    s = pd.Series([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        wilder_sum_smooth(s, window=1)
    with pytest.raises(ValueError):
        wilder_mean_smooth(s, window=0)
    with pytest.raises(ValueError):
        ema_seeded(s, window=0)


def test_wilder_smooth_short_series_is_all_nan():
    s = pd.Series([1.0, 2.0, 3.0])
    result = wilder_mean_smooth(s, window=10)
    assert result.isna().all()
