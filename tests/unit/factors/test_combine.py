from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.exceptions import AlignmentError
from quant_core.factors.combine import combine_factors


def test_combine_equal_weight_default():
    a = pd.Series([1.0, 2.0, 3.0])
    b = pd.Series([3.0, 2.0, 1.0])
    result = combine_factors({"a": a, "b": b})
    # equal weight, normalized: 0.5*a + 0.5*b
    np.testing.assert_allclose(result.to_numpy(), [2.0, 2.0, 2.0])


def test_combine_explicit_weights_normalized():
    a = pd.Series([1.0, 0.0])
    b = pd.Series([0.0, 1.0])
    result = combine_factors({"a": a, "b": b}, weights={"a": 3.0, "b": 1.0})
    # normalized to 0.75/0.25
    np.testing.assert_allclose(result.to_numpy(), [0.75, 0.25])


def test_combine_unnormalized():
    a = pd.Series([1.0, 2.0])
    b = pd.Series([1.0, 1.0])
    result = combine_factors({"a": a, "b": b}, weights={"a": 2.0, "b": 3.0}, normalize=False)
    np.testing.assert_allclose(result.to_numpy(), [2 * 1 + 3 * 1, 2 * 2 + 3 * 1])


def test_combine_missing_weight_defaults_to_one():
    a = pd.Series([1.0])
    b = pd.Series([1.0])
    result = combine_factors({"a": a, "b": b}, weights={"a": 3.0}, normalize=False)
    # b defaults to weight 1.0
    np.testing.assert_allclose(result.to_numpy(), [3.0 * 1 + 1.0 * 1])


def test_combine_single_factor_is_itself():
    a = pd.Series([1.0, -2.0, 3.0])
    result = combine_factors({"a": a})
    np.testing.assert_allclose(result.to_numpy(), a.to_numpy())


def test_combine_rejects_empty():
    with pytest.raises(ValueError):
        combine_factors({})


def test_combine_rejects_unknown_weight_key():
    a = pd.Series([1.0])
    with pytest.raises(ValueError):
        combine_factors({"a": a}, weights={"b": 1.0})


def test_combine_rejects_misaligned_panels():
    a = pd.Series([1.0, 2.0], index=[0, 1])
    b = pd.Series([1.0, 2.0], index=[1, 2])
    with pytest.raises(AlignmentError):
        combine_factors({"a": a, "b": b})


def test_combine_rejects_zero_weight_sum_when_normalizing():
    a = pd.Series([1.0])
    b = pd.Series([1.0])
    with pytest.raises(ValueError):
        combine_factors({"a": a, "b": b}, weights={"a": 1.0, "b": -1.0})


def test_combine_does_not_mutate_input():
    a = pd.Series([1.0, 2.0])
    b = pd.Series([3.0, 4.0])
    a_before, b_before = a.copy(), b.copy()
    combine_factors({"a": a, "b": b})
    pd.testing.assert_series_equal(a, a_before)
    pd.testing.assert_series_equal(b, b_before)
