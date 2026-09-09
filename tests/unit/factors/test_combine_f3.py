"""Unit tests for the F3 additions to quant_core.factors.combine: vec_avg,
vec_sum, vec_min, vec_max.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.exceptions import AlignmentError
from quant_core.factors.combine import vec_avg, vec_max, vec_min, vec_sum


def test_vec_avg_hand_computed():
    a = pd.Series([1.0, np.nan, 3.0])
    b = pd.Series([3.0, 5.0, np.nan])
    c = pd.Series([np.nan, 6.0, 7.0])
    result = vec_avg(a, b, c)
    # idx0: mean(1,3) = 2; idx1: mean(5,6)=5.5; idx2: mean(3,7)=5
    np.testing.assert_allclose(result.to_numpy(), [2.0, 5.5, 5.0])


def test_vec_avg_all_nan_position_is_nan():
    a = pd.Series([np.nan])
    b = pd.Series([np.nan])
    result = vec_avg(a, b)
    assert result.isna().all()


def test_vec_sum_all_nan_position_is_zero():
    a = pd.Series([np.nan])
    b = pd.Series([np.nan])
    result = vec_sum(a, b)
    np.testing.assert_allclose(result.to_numpy(), [0.0])


def test_vec_sum_hand_computed():
    a = pd.Series([1.0, 2.0])
    b = pd.Series([3.0, 4.0])
    c = pd.Series([5.0, 6.0])
    result = vec_sum(a, b, c)
    np.testing.assert_allclose(result.to_numpy(), [9.0, 12.0])


def test_vec_min_ignores_nan():
    a = pd.Series([1.0, np.nan])
    b = pd.Series([np.nan, 2.0])
    c = pd.Series([3.0, 5.0])
    result = vec_min(a, b, c)
    np.testing.assert_allclose(result.to_numpy(), [1.0, 2.0])


def test_vec_max_ignores_nan():
    a = pd.Series([1.0, np.nan])
    b = pd.Series([np.nan, 2.0])
    c = pd.Series([3.0, 5.0])
    result = vec_max(a, b, c)
    np.testing.assert_allclose(result.to_numpy(), [3.0, 5.0])


def test_vec_min_all_nan_position_is_nan():
    a = pd.Series([np.nan])
    b = pd.Series([np.nan])
    result = vec_min(a, b)
    assert result.isna().all()


def test_vec_functions_require_at_least_one_argument():
    with pytest.raises(ValueError):
        vec_avg()
    with pytest.raises(ValueError):
        vec_sum()
    with pytest.raises(ValueError):
        vec_min()
    with pytest.raises(ValueError):
        vec_max()


def test_vec_avg_single_argument_is_itself():
    a = pd.Series([1.0, 2.0, np.nan])
    result = vec_avg(a)
    np.testing.assert_allclose(result.to_numpy(), a.to_numpy(), equal_nan=True)


def test_vec_functions_reject_misaligned_inputs():
    a = pd.Series([1.0, 2.0], index=[0, 1])
    b = pd.Series([1.0, 2.0], index=[1, 2])
    with pytest.raises(AlignmentError):
        vec_avg(a, b)


def test_vec_functions_match_pd_concat_reduce_for_series_args():
    """The formula these replace, still valid for plain Series arguments."""
    rng = np.random.default_rng(1)
    a = pd.Series(rng.normal(size=20))
    b = pd.Series(rng.normal(size=20))
    a = a.mask(rng.random(20) < 0.2)
    b = b.mask(rng.random(20) < 0.2)
    c = pd.Series(rng.normal(size=20))

    stacked = pd.concat([a, b, c], axis=1)
    np.testing.assert_allclose(
        vec_avg(a, b, c).to_numpy(), stacked.mean(axis=1).to_numpy(), equal_nan=True
    )
    np.testing.assert_allclose(
        vec_sum(a, b, c).to_numpy(), stacked.sum(axis=1).to_numpy(), equal_nan=True
    )
    np.testing.assert_allclose(
        vec_min(a, b, c).to_numpy(), stacked.min(axis=1).to_numpy(), equal_nan=True
    )
    np.testing.assert_allclose(
        vec_max(a, b, c).to_numpy(), stacked.max(axis=1).to_numpy(), equal_nan=True
    )


def test_vec_functions_do_not_mutate_input():
    a = pd.Series([1.0, 2.0])
    b = pd.Series([3.0, 4.0])
    a_before, b_before = a.copy(), b.copy()
    vec_avg(a, b)
    vec_sum(a, b)
    vec_min(a, b)
    vec_max(a, b)
    pd.testing.assert_series_equal(a, a_before)
    pd.testing.assert_series_equal(b, b_before)
