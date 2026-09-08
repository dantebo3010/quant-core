from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core.signals.crossover import cross_above, cross_below


def test_cross_above_hand_computed():
    left = pd.Series([1.0, 2.0, 3.0, 2.0])
    right = pd.Series([2.0, 2.0, 2.0, 2.0])
    result = cross_above(left, right)
    assert list(result) == [False, False, True, False]


def test_cross_below_hand_computed():
    left = pd.Series([3.0, 2.0, 1.0, 2.0])
    right = pd.Series([2.0, 2.0, 2.0, 2.0])
    result = cross_below(left, right)
    assert list(result) == [False, False, True, False]


def test_cross_above_first_bar_is_false_not_nan():
    left = pd.Series([5.0, 1.0])
    right = pd.Series([1.0, 5.0])
    result = cross_above(left, right)
    assert result.iloc[0] == False
    assert not np.isnan(result.iloc[0])
