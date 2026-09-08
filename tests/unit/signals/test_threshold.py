from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.signals.threshold import threshold_signal


def test_threshold_signal_hand_computed():
    values = pd.Series([0.5, 1.5, -1.5, 0.0])
    result = threshold_signal(values, lower=-1.0, upper=1.0)
    assert list(result) == [0.0, 1.0, -1.0, 0.0]


def test_threshold_signal_boundary_is_zero():
    values = pd.Series([1.0, -1.0])
    result = threshold_signal(values, lower=-1.0, upper=1.0)
    assert list(result) == [0.0, 0.0]


def test_threshold_signal_requires_at_least_one_bound():
    with pytest.raises(ValueError):
        threshold_signal(pd.Series([1.0]))


def test_threshold_signal_only_upper():
    result = threshold_signal(pd.Series([0.5, 2.0]), upper=1.0)
    assert list(result) == [0.0, 1.0]


def test_threshold_signal_only_lower():
    result = threshold_signal(pd.Series([-2.0, 0.5]), lower=-1.0)
    assert list(result) == [-1.0, 0.0]


def test_threshold_signal_propagates_nan_by_default():
    values = pd.Series([1.5, np.nan])
    result = threshold_signal(values, lower=-1.0, upper=1.0)
    assert result.iloc[0] == 1.0
    assert np.isnan(result.iloc[1])


def test_threshold_signal_raise_policy():
    values = pd.Series([1.0, np.nan])
    with pytest.raises(ValueError):
        threshold_signal(values, upper=0.5, nan_policy="raise")


def test_threshold_signal_rejects_unknown_nan_policy():
    with pytest.raises(ValueError):
        threshold_signal(pd.Series([1.0]), upper=0.5, nan_policy="omit")
