from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.factors.cross_section import (
    cross_rank,
    cross_zscore,
    demean,
    quantile_bucket,
    winsorize,
)


def test_cross_rank_hand_computed():
    panel = pd.DataFrame({"A": [1.0, 4.0], "B": [2.0, 3.0], "C": [3.0, 2.0]})
    result = cross_rank(panel)
    np.testing.assert_allclose(result.loc[0].to_numpy(), [1 / 3, 2 / 3, 1.0])


def test_cross_rank_nan_preserved():
    panel = pd.DataFrame({"A": [1.0], "B": [np.nan], "C": [3.0]})
    result = cross_rank(panel)
    assert pd.isna(result.loc[0, "B"])
    assert result.loc[0, "A"] == pytest.approx(0.5)
    assert result.loc[0, "C"] == pytest.approx(1.0)


def test_cross_rank_clip():
    panel = pd.DataFrame({"A": [1.0], "B": [2.0], "C": [3.0], "D": [4.0], "E": [5.0]})
    result = cross_rank(panel, clip=(0.3, 0.7))
    assert result.loc[0].min() >= 0.3
    assert result.loc[0].max() <= 0.7


def test_cross_zscore_hand_computed():
    panel = pd.DataFrame({"A": [1.0], "B": [2.0], "C": [3.0]})
    result = cross_zscore(panel, ddof=1)
    np.testing.assert_allclose(result.loc[0].to_numpy(), [-1.0, 0.0, 1.0])


def test_cross_zscore_zero_variance_policies():
    panel = pd.DataFrame({"A": [5.0], "B": [5.0], "C": [5.0]})
    nan_result = cross_zscore(panel, zero_variance="nan")
    assert nan_result.loc[0].isna().all()

    zero_result = cross_zscore(panel, zero_variance="zero")
    np.testing.assert_allclose(zero_result.loc[0].to_numpy(), [0.0, 0.0, 0.0])

    with pytest.raises(ValueError):
        cross_zscore(panel, zero_variance="raise")


def test_cross_zscore_ddof_matters():
    panel = pd.DataFrame({"A": [1.0], "B": [2.0], "C": [3.0], "D": [4.0]})
    z0 = cross_zscore(panel, ddof=0)
    z1 = cross_zscore(panel, ddof=1)
    assert not np.allclose(z0.loc[0].to_numpy(), z1.loc[0].to_numpy())


def test_winsorize_requires_method():
    panel = pd.DataFrame({"A": [1.0], "B": [2.0]})
    with pytest.raises(TypeError):
        winsorize(panel)


def test_winsorize_unknown_method_raises():
    panel = pd.DataFrame({"A": [1.0], "B": [2.0]})
    with pytest.raises(ValueError):
        winsorize(panel, method="bogus")


def test_winsorize_quantile_clips_extremes():
    panel = pd.DataFrame({str(i): [float(i)] for i in range(100)})
    result = winsorize(panel, method="quantile", limits=(0.05, 0.05))
    row = result.loc[0]
    assert row.min() > 0.0
    assert row.max() < 99.0


def test_winsorize_mad_clips_extremes():
    values = [10.0] * 20 + [1000.0]
    panel = pd.DataFrame({str(i): [v] for i, v in enumerate(values)})
    result = winsorize(panel, method="mad", mad_n=3.0)
    assert result.loc[0].max() < 1000.0


def test_winsorize_quantile_vs_mad_differ_on_heavy_tail():
    values = [10.0] * 20 + [1000.0]
    panel = pd.DataFrame({str(i): [v] for i, v in enumerate(values)})
    q = winsorize(panel, method="quantile", limits=(0.01, 0.01))
    m = winsorize(panel, method="mad", mad_n=3.0)
    assert not np.allclose(q.loc[0].to_numpy(), m.loc[0].to_numpy())


def test_demean_per_group():
    panel = pd.DataFrame({"A": [1.0, 2.0], "B": [3.0, 4.0], "C": [10.0, 20.0]})
    industry = pd.Series({"A": "tech", "B": "tech", "C": "finance"})
    result = demean(panel, by=industry)
    assert result.loc[0, "A"] == pytest.approx(-1.0)
    assert result.loc[0, "B"] == pytest.approx(1.0)
    assert result.loc[0, "C"] == pytest.approx(0.0)


def test_quantile_bucket_labels_range():
    panel = pd.DataFrame({str(i): [float(i)] for i in range(20)})
    result = quantile_bucket(panel, n_buckets=4)
    valid = result.loc[0].dropna()
    assert valid.min() == 0
    assert valid.max() == 3


def test_quantile_bucket_insufficient_data_is_nan():
    panel = pd.DataFrame({"A": [1.0], "B": [2.0]})
    result = quantile_bucket(panel, n_buckets=5)
    assert result.loc[0].isna().all()


def test_quantile_bucket_breaks_ties_and_uses_all_buckets():
    panel = pd.DataFrame([([1.0] * 4) + ([2.0] * 4)], columns=list("abcdefgh"))
    result = quantile_bucket(panel, n_buckets=4)
    assert result.loc[0].tolist() == [0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0]


def test_quantile_bucket_rejects_non_positive_bucket_count():
    with pytest.raises(ValueError):
        quantile_bucket(pd.DataFrame({"A": [1.0]}), n_buckets=0)


def test_cross_section_functions_do_not_mutate_input(panel_factory):
    panel = panel_factory(10, 8, seed=1, holes=True)
    before = panel.copy()
    cross_rank(panel)
    cross_zscore(panel)
    winsorize(panel, method="quantile")
    winsorize(panel, method="mad")
    quantile_bucket(panel, n_buckets=3)
    pd.testing.assert_frame_equal(panel, before)


def test_quantile_bucket_handles_mixed_nan_and_inf() -> None:
    """NaN must stay NaN and +/-inf must receive valid buckets when both appear in a row."""
    panel = pd.DataFrame(
        [[np.nan, 1.0, 2.0, np.inf, np.inf, -np.inf, 3.0, 4.0, 5.0, 6.0]],
        columns=[f"C{i}" for i in range(10)],
    )
    got = quantile_bucket(panel, n_buckets=3)
    valid = panel.iloc[0].dropna()
    exp_labels = pd.qcut(valid.rank(method="first"), 3, labels=False)
    expected = pd.Series(np.nan, index=panel.columns, dtype=float)
    expected.loc[valid.index] = exp_labels.astype(float)
    assert got.iloc[0].equals(expected)
