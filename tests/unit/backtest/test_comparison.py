from __future__ import annotations

import pandas as pd
import pytest

from quant_core.backtest.comparison import compare_paths, reconcile_vectorized_and_event_results


def test_compare_paths_normalizes_to_one():
    idx = pd.date_range("2024-01-01", periods=3, freq="D")
    a = pd.Series([100.0, 110.0, 121.0], index=idx, name="a")
    b = pd.Series([50.0, 55.0, 60.5], index=idx, name="b")
    result = compare_paths(a, b)
    assert result["a"].iloc[0] == pytest.approx(1.0)
    assert result["b"].iloc[0] == pytest.approx(1.0)
    assert result["a"].iloc[1] == pytest.approx(1.1)


def test_compare_paths_raw_when_not_normalized():
    idx = pd.date_range("2024-01-01", periods=2, freq="D")
    a = pd.Series([100.0, 110.0], index=idx, name="a")
    result = compare_paths(a, normalize=False)
    assert result["a"].iloc[0] == pytest.approx(100.0)


def test_compare_paths_deduplicates_unnamed_columns():
    idx = pd.date_range("2024-01-01", periods=2, freq="D")
    a = pd.Series([1.0, 2.0], index=idx)
    b = pd.Series([3.0, 4.0], index=idx)
    result = compare_paths(a, b)
    assert list(result.columns) == ["path_0", "path_1"]


def test_reconcile_matches_within_tolerance():
    idx = pd.date_range("2024-01-01", periods=3, freq="D")
    a = pd.Series([1.0, 2.0, 3.0], index=idx)
    b = pd.Series([1.0001, 2.0, 2.9999], index=idx)
    result = reconcile_vectorized_and_event_results(a, b, tolerance=0.001)
    assert result.matches
    assert result.n_compared == 3


def test_reconcile_detects_mismatch():
    idx = pd.date_range("2024-01-01", periods=2, freq="D")
    a = pd.Series([1.0, 2.0], index=idx)
    b = pd.Series([1.0, 2.5], index=idx)
    result = reconcile_vectorized_and_event_results(a, b, tolerance=0.01)
    assert not result.matches
    assert result.max_abs_diff == pytest.approx(0.5)


def test_reconcile_rejects_mismatched_index():
    a = pd.Series([1.0], index=pd.date_range("2024-01-01", periods=1))
    b = pd.Series([1.0], index=pd.date_range("2024-01-02", periods=1))
    with pytest.raises(ValueError):
        reconcile_vectorized_and_event_results(a, b, tolerance=0.01)
