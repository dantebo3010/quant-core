from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.portfolio.scoring import rank_weights, softmax_weights, zscore_weights


def test_rank_weights_long_only_hand_computed():
    scores = pd.Series([3.0, 1.0, 2.0])
    result = rank_weights(scores, long_only=True)
    # ranks: 3->3, 1->1, 2->2 ; sum=6
    np.testing.assert_allclose(result, [3 / 6, 1 / 6, 2 / 6])


def test_rank_weights_sums_to_one_long_only():
    scores = pd.Series([5.0, 3.0, 1.0, 4.0, 2.0])
    assert rank_weights(scores).sum() == pytest.approx(1.0)


def test_rank_weights_long_short_centers_around_zero():
    scores = pd.Series([1.0, 2.0, 3.0, 4.0])
    result = rank_weights(scores, long_only=False)
    assert result.sum() == pytest.approx(0.0, abs=1e-9)
    assert np.abs(result).sum() == pytest.approx(1.0)


def test_zscore_weights_long_short_hand_computed():
    scores = pd.Series([1.0, 2.0, 3.0])
    result = zscore_weights(scores, long_short=True)
    assert result.sum() == pytest.approx(0.0, abs=1e-9)
    assert result[2] > result[0]


def test_zscore_weights_long_only_clips_negative():
    scores = pd.Series([1.0, 2.0, 3.0])
    result = zscore_weights(scores, long_short=False)
    assert (result >= 0).all()
    assert result.sum() == pytest.approx(1.0)


def test_zscore_weights_zero_variance_is_all_zero():
    scores = pd.Series([5.0, 5.0, 5.0])
    result = zscore_weights(scores)
    np.testing.assert_allclose(result, [0.0, 0.0, 0.0])


def test_softmax_weights_hand_computed():
    scores = pd.Series([0.0, 0.0])
    result = softmax_weights(scores)
    np.testing.assert_allclose(result, [0.5, 0.5])


def test_softmax_weights_sums_to_one_and_nonnegative():
    scores = pd.Series([1.0, 5.0, -2.0, 3.0])
    result = softmax_weights(scores)
    assert result.sum() == pytest.approx(1.0)
    assert (result >= 0).all()


def test_softmax_weights_higher_score_gets_more_weight():
    scores = pd.Series([1.0, 10.0])
    result = softmax_weights(scores)
    assert result[1] > result[0]


def test_softmax_weights_rejects_non_positive_temperature():
    with pytest.raises(ValueError):
        softmax_weights(pd.Series([1.0]), temperature=0.0)
