from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.signals.ranking import long_short_quantiles, top_k_signal


def test_top_k_signal_long_hand_computed():
    scores = pd.Series([5.0, 3.0, 1.0, 4.0, 2.0])
    result = top_k_signal(scores, 2, long=True)
    assert list(result) == [True, False, False, True, False]


def test_top_k_signal_short_hand_computed():
    scores = pd.Series([5.0, 3.0, 1.0, 4.0, 2.0])
    result = top_k_signal(scores, 2, long=False)
    assert list(result) == [False, False, True, False, True]


def test_top_k_signal_ties_first_gives_exactly_k():
    scores = pd.Series([1.0, 1.0, 1.0, 0.0])
    result = top_k_signal(scores, 2, long=True, ties="first")
    assert result.sum() == 2
    assert list(result)[:2] == [True, True]  # earliest two tied entries win


def test_top_k_signal_ties_min_can_exceed_k():
    scores = pd.Series([1.0, 1.0, 1.0, 0.0])
    result = top_k_signal(scores, 2, long=True, ties="min")
    assert result.sum() == 3  # all three tied entries admitted


def test_top_k_signal_ignores_nan():
    scores = pd.Series([np.nan, 3.0, 2.0, 1.0])
    result = top_k_signal(scores, 4, long=True)
    assert result.iloc[0] == False
    assert result.sum() == 3


def test_top_k_signal_k_zero_or_negative_is_all_false():
    scores = pd.Series([1.0, 2.0])
    assert not top_k_signal(scores, 0).any()
    assert not top_k_signal(scores, -1).any()


def test_long_short_quantiles_hand_computed():
    scores = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    result = long_short_quantiles(scores, long_quantile=0.2, short_quantile=0.2)
    # top 20% (>= 90th pct = 9.1) -> just 10.0; bottom 20% (<= 10th pct = 1.9) -> just 1.0
    assert result.iloc[-1] == 1.0
    assert result.iloc[0] == -1.0
    assert result.iloc[4] == 0.0


def test_long_short_quantiles_rejects_overlapping_buckets():
    scores = pd.Series([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        long_short_quantiles(scores, long_quantile=0.7, short_quantile=0.5)


def test_long_short_quantiles_rejects_out_of_range():
    scores = pd.Series([1.0, 2.0])
    with pytest.raises(ValueError):
        long_short_quantiles(scores, long_quantile=0.0, short_quantile=0.2)
    with pytest.raises(ValueError):
        long_short_quantiles(scores, long_quantile=0.2, short_quantile=1.5)


def test_long_short_quantiles_propagates_nan():
    scores = pd.Series([1.0, np.nan, 3.0])
    result = long_short_quantiles(scores, long_quantile=0.5, short_quantile=0.5)
    assert np.isnan(result.iloc[1])


def test_long_short_quantiles_all_tied_scores_is_neutral_not_all_short():
    # With every score identical, the 50th-percentile long and short
    # cutoffs coincide, so every score satisfies both the ">=" and "<="
    # conditions. Applying long-then-short sequentially would let the
    # short assignment silently overwrite every long one, making a
    # supposedly 50/50 long/short split come out entirely short. There is
    # no real separation in tied data, so the correct answer is neutral.
    scores = pd.Series([5.0, 5.0, 5.0, 5.0])
    result = long_short_quantiles(scores, long_quantile=0.5, short_quantile=0.5)
    assert list(result) == [0.0, 0.0, 0.0, 0.0]


def test_long_short_quantiles_partial_tie_at_cutoff_is_neutral_for_tied_values_only():
    scores = pd.Series([1.0, 5.0, 5.0, 5.0, 9.0])
    result = long_short_quantiles(scores, long_quantile=0.5, short_quantile=0.5)
    # median (5.0) is both the long and short cutoff here -> neutral;
    # the clear extremes are still correctly classified.
    assert result.iloc[0] == -1.0
    assert result.iloc[4] == 1.0
    assert list(result.iloc[1:4]) == [0.0, 0.0, 0.0]
