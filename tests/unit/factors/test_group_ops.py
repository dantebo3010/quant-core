from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.factors.group_ops import (
    group_mean,
    group_neutralize,
    group_rank,
    group_vector_neut,
    group_zscore,
    vector_neut,
)


def test_vector_neut_removes_linear_component():
    x = pd.Series([1.0, 2.0, 3.0, 4.0])
    y = 3.0 * x
    result = vector_neut(y, x)
    np.testing.assert_allclose(result.to_numpy(), 0.0, atol=1e-8)


def test_vector_neut_zero_norm_x_demeans_y():
    x = pd.Series([0.0, 0.0, 0.0])
    y = pd.Series([1.0, 2.0, 3.0])
    result = vector_neut(y, x)
    np.testing.assert_allclose(result.to_numpy(), (y - y.mean()).to_numpy())


def test_vector_neut_insufficient_data_is_nan():
    x = pd.Series([1.0])
    y = pd.Series([2.0])
    result = vector_neut(y, x)
    assert result.isna().all()


def test_group_neutralize_zero_mean_per_group():
    s = pd.Series([1.0, 2.0, 10.0, 20.0])
    group = pd.Series(["a", "a", "b", "b"])
    result = group_neutralize(s, group=group)
    assert result[:2].mean() == pytest.approx(0.0)
    assert result[2:].mean() == pytest.approx(0.0)


def test_group_mean_broadcasts_correctly():
    s = pd.Series([1.0, 3.0, 10.0, 20.0])
    group = pd.Series(["a", "a", "b", "b"])
    result = group_mean(s, group=group)
    np.testing.assert_allclose(result.to_numpy(), [2.0, 2.0, 15.0, 15.0])


def test_group_rank_bounded_0_1_per_group():
    s = pd.Series([1.0, 2.0, 3.0, 100.0, 200.0])
    group = pd.Series(["a", "a", "a", "b", "b"])
    result = group_rank(s, group=group)
    assert (result > 0).all() and (result <= 1).all()
    assert result.iloc[2] == pytest.approx(1.0)  # highest in group a


def test_group_zscore_zero_mean_per_group():
    s = pd.Series([1.0, 2.0, 3.0, 10.0, 20.0, 30.0])
    group = pd.Series(["a", "a", "a", "b", "b", "b"])
    result = group_zscore(s, group=group)
    assert result[:3].mean() == pytest.approx(0.0, abs=1e-6)
    assert result[3:].mean() == pytest.approx(0.0, abs=1e-6)


def test_group_vector_neut_removes_group_mean_after_vector_neut():
    x = pd.Series([1.0, 2.0, 3.0, 4.0])
    y = 3.0 * x + pd.Series([10.0, 10.0, -10.0, -10.0])  # linear + group offset
    group = pd.Series(["a", "a", "b", "b"])
    result = group_vector_neut(y, x, group=group)
    # group_vector_neut = group_neutralize(vector_neut(y, x), group) --
    # whatever vector_neut's global residual looks like, group_neutralize's
    # own per-group mean-zero guarantee must still hold on top of it.
    assert result[:2].mean() == pytest.approx(0.0, abs=1e-9)
    assert result[2:].mean() == pytest.approx(0.0, abs=1e-9)


def test_group_ops_do_not_mutate_input():
    s = pd.Series([1.0, 2.0, 3.0, 4.0])
    group = pd.Series(["a", "a", "b", "b"])
    s_before, g_before = s.copy(), group.copy()
    group_neutralize(s, group=group)
    group_rank(s, group=group)
    group_zscore(s, group=group)
    pd.testing.assert_series_equal(s, s_before)
    pd.testing.assert_series_equal(group, g_before)
