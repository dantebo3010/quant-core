from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.evaluation.resampling import (
    block_bootstrap_ic_test,
    block_bootstrap_mean,
    permutation_test_mean,
)


def test_block_bootstrap_mean_requires_rng():
    with pytest.raises(TypeError):
        block_bootstrap_mean(np.array([1.0, 2.0, 3.0]), block_size=2, n_bootstrap=10)


def test_block_bootstrap_mean_output_shape():
    rng = np.random.default_rng(1)
    result = block_bootstrap_mean(np.arange(20, dtype=float), block_size=4, n_bootstrap=50, rng=rng)
    assert result.shape == (50,)


def test_block_bootstrap_mean_empty_input():
    rng = np.random.default_rng(1)
    result = block_bootstrap_mean(np.array([]), block_size=4, n_bootstrap=10, rng=rng)
    assert result.size == 0


def test_block_bootstrap_mean_constant_series_all_same():
    rng = np.random.default_rng(1)
    result = block_bootstrap_mean(np.full(30, 5.0), block_size=3, n_bootstrap=20, rng=rng)
    np.testing.assert_allclose(result, 5.0)


def test_block_bootstrap_mean_deterministic_given_same_rng_state():
    a = block_bootstrap_mean(
        np.arange(20, dtype=float), block_size=4, n_bootstrap=10, rng=np.random.default_rng(42)
    )
    b = block_bootstrap_mean(
        np.arange(20, dtype=float), block_size=4, n_bootstrap=10, rng=np.random.default_rng(42)
    )
    np.testing.assert_array_equal(a, b)


def test_block_bootstrap_ic_test_short_series_returns_nan_dict():
    result = block_bootstrap_ic_test(pd.Series([0.1, 0.2]), rng=np.random.default_rng(1))
    assert np.isnan(result["mean_ic"])
    assert result["is_significant"] is False


def test_block_bootstrap_ic_test_strong_positive_ic_is_significant(rng):
    ic_series = pd.Series(rng.normal(0.15, 0.02, size=60))
    result = block_bootstrap_ic_test(ic_series, n_bootstrap=200, rng=rng)
    assert result["mean_ic"] > 0
    assert result["bootstrap_p_value"] < 0.1
    assert result["n_periods"] == 60


def test_block_bootstrap_ic_test_requires_rng():
    with pytest.raises(TypeError):
        block_bootstrap_ic_test(pd.Series([0.1] * 20))


def test_permutation_test_mean_requires_rng():
    with pytest.raises(TypeError):
        permutation_test_mean(np.array([1.0, 2.0]), n_permutations=100)


def test_permutation_test_mean_empty_input():
    rng = np.random.default_rng(1)
    result = permutation_test_mean(np.array([]), n_permutations=100, rng=rng)
    assert np.isnan(result["observed_mean"])
    assert np.isnan(result["p_value"])
    assert result["n_obs"] == 0


def test_permutation_test_mean_drops_nan():
    with_nan = permutation_test_mean(
        np.array([0.1, np.nan, 0.2, -0.05]), n_permutations=500, rng=np.random.default_rng(1)
    )
    without_nan = permutation_test_mean(
        np.array([0.1, 0.2, -0.05]), n_permutations=500, rng=np.random.default_rng(1)
    )
    assert with_nan["n_obs"] == 3
    assert with_nan["observed_mean"] == pytest.approx(without_nan["observed_mean"])


def test_permutation_test_mean_strong_positive_mean_is_significant(rng):
    values = rng.normal(0.05, 0.01, size=60)
    result = permutation_test_mean(values, n_permutations=2000, rng=rng, alternative="greater")
    assert result["observed_mean"] > 0
    assert result["p_value"] < 0.01
    assert result["n_obs"] == 60


def test_permutation_test_mean_zero_mean_data_is_not_significant():
    rng = np.random.default_rng(7)
    values = rng.normal(0.0, 0.02, size=200)
    result = permutation_test_mean(values, n_permutations=2000, rng=rng)
    # A single draw from a true-null process can still land under 0.05
    # (that's the false-positive rate by construction) -- 0.01 keeps this
    # non-flaky while still distinguishing from the strong-signal case above.
    assert result["p_value"] > 0.01


def test_permutation_test_mean_symmetric_around_zero_for_symmetric_data():
    # For data symmetric about zero, greater/less p-values should be
    # complementary-ish and two-sided should be roughly double the smaller one.
    rng = np.random.default_rng(11)
    values = rng.normal(0.0, 0.02, size=100)
    two_sided = permutation_test_mean(values, n_permutations=5000, rng=np.random.default_rng(3))
    greater = permutation_test_mean(
        values, n_permutations=5000, rng=np.random.default_rng(3), alternative="greater"
    )
    less = permutation_test_mean(
        values, n_permutations=5000, rng=np.random.default_rng(3), alternative="less"
    )
    assert greater["p_value"] + less["p_value"] == pytest.approx(1.0, abs=0.05)
    assert two_sided["p_value"] == pytest.approx(
        2 * min(greater["p_value"], less["p_value"]), abs=0.05
    )


def test_permutation_test_mean_rejects_unknown_alternative():
    rng = np.random.default_rng(1)
    with pytest.raises(ValueError):
        permutation_test_mean(np.array([0.1, 0.2]), n_permutations=10, rng=rng, alternative="bogus")


def test_permutation_test_mean_deterministic_given_same_rng_state():
    values = np.array([0.05, -0.02, 0.03, 0.01, -0.01])
    a = permutation_test_mean(values, n_permutations=100, rng=np.random.default_rng(42))
    b = permutation_test_mean(values, n_permutations=100, rng=np.random.default_rng(42))
    assert a == b
