from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.evaluation.resampling import block_bootstrap_ic_test, block_bootstrap_mean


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
    a = block_bootstrap_mean(np.arange(20, dtype=float), block_size=4, n_bootstrap=10, rng=np.random.default_rng(42))
    b = block_bootstrap_mean(np.arange(20, dtype=float), block_size=4, n_bootstrap=10, rng=np.random.default_rng(42))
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
