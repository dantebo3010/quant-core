from __future__ import annotations

import pandas as pd
import pytest

from quant_core.signals.combination import combine_signals


def test_combine_signals_vote_majority():
    a = pd.Series([1.0, -1.0, 1.0])
    b = pd.Series([1.0, -1.0, -1.0])
    c = pd.Series([1.0, 1.0, -1.0])
    result = combine_signals([a, b, c])
    assert list(result) == [1.0, -1.0, -1.0]


def test_combine_signals_vote_exact_tie_is_zero():
    a = pd.Series([1.0])
    b = pd.Series([-1.0])
    result = combine_signals([a, b])
    assert list(result) == [0.0]


def test_combine_signals_mean():
    a = pd.Series([1.0, 0.5])
    b = pd.Series([0.0, 0.5])
    result = combine_signals([a, b], method="mean")
    assert list(result) == [0.5, 0.5]


def test_combine_signals_weighted():
    a = pd.Series([1.0])
    b = pd.Series([-1.0])
    result = combine_signals([a, b], weights=[3.0, 1.0])
    assert list(result) == [1.0]  # weighted sum = 2.0 -> sign 1


def test_combine_signals_rejects_empty():
    with pytest.raises(ValueError):
        combine_signals([])


def test_combine_signals_rejects_mismatched_index():
    a = pd.Series([1.0, 2.0])
    b = pd.Series([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        combine_signals([a, b])


def test_combine_signals_rejects_weight_length_mismatch():
    a = pd.Series([1.0])
    b = pd.Series([1.0])
    with pytest.raises(ValueError):
        combine_signals([a, b], weights=[1.0])


def test_combine_signals_rejects_unknown_method():
    a = pd.Series([1.0])
    with pytest.raises(ValueError):
        combine_signals([a], method="bogus")


def test_combine_signals_mean_rejects_zero_weight_sum():
    a = pd.Series([1.0])
    b = pd.Series([1.0])
    with pytest.raises(ValueError):
        combine_signals([a, b], weights=[1.0, -1.0], method="mean")
