"""Property tests for quant_core.evaluation.splitting -- the leakage
guarantees are the entire reason this module exists (docs/migration/
inventory.md B13), so they get dedicated, randomized coverage rather than
just hand-picked examples.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from quant_core.evaluation.splitting import purged_kfold_split, walk_forward_split


@pytest.mark.parametrize("seed", range(20))
def test_walk_forward_split_never_leaks_future_into_train(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(50, 2000))
    min_train = int(rng.integers(5, 100))
    min_test = int(rng.integers(5, 100))
    n_windows = int(rng.integers(1, 8))
    train_ratio = float(rng.uniform(0.3, 0.95))
    expanding = bool(rng.integers(0, 2))

    folds = walk_forward_split(
        n,
        min_train=min_train,
        min_test=min_test,
        n_windows=n_windows,
        train_ratio=train_ratio,
        expanding=expanding,
    )
    for f in folds:
        assert f.train_end <= f.test_start
        assert f.train_start < f.train_end
        assert f.test_start < f.test_end
        assert f.train_end - f.train_start >= min_train
        assert f.test_end - f.test_start >= min_test
        assert 0 <= f.train_start
        assert f.test_end <= n


@pytest.mark.parametrize("seed", range(20))
def test_purged_kfold_split_never_leaks_future_into_train(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(100, 3000))
    n_train = int(rng.integers(10, 200))
    n_test = int(rng.integers(5, 100))
    embargo = int(rng.integers(0, 20))
    purge = int(rng.integers(0, 20))
    n_splits = int(rng.integers(1, 8))
    expanding = bool(rng.integers(0, 2))

    folds = purged_kfold_split(
        n,
        n_train=n_train,
        n_test=n_test,
        embargo=embargo,
        purge=purge,
        n_splits=n_splits,
        expanding=expanding,
    )
    for f in folds:
        # The embargo gap: the training set's raw (pre-embargo) end never
        # gets closer to test_start than `purge`, and the *used* training
        # end is embargo positions before that -- so no test position is
        # ever within `embargo` positions of a used training position, and
        # the gap between used-train-end and test-start is at least purge.
        assert f.test_start - f.train_end >= purge
        assert f.train_start < f.train_end
        assert f.test_start < f.test_end
        assert f.train_end - f.train_start >= 10
        assert f.test_end - f.test_start >= 5
        assert 0 <= f.train_start
        assert f.test_end <= n


@pytest.mark.parametrize("seed", range(10))
def test_purged_kfold_split_folds_do_not_reorder_train_before_earlier_test(seed):
    # Expanding folds must never have a later fold's test set start before
    # an earlier fold's -- monotonic non-decreasing test_start.
    rng = np.random.default_rng(seed)
    n = int(rng.integers(500, 3000))
    folds = purged_kfold_split(
        n,
        n_train=int(rng.integers(20, 100)),
        n_test=int(rng.integers(10, 60)),
        embargo=int(rng.integers(0, 10)),
        n_splits=int(rng.integers(2, 6)),
        expanding=True,
    )
    starts = [f.test_start for f in folds]
    assert starts == sorted(starts)


@pytest.mark.parametrize("seed", range(10))
def test_walk_forward_split_test_windows_do_not_overlap_across_folds(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(200, 3000))
    folds = walk_forward_split(
        n,
        min_train=int(rng.integers(10, 60)),
        min_test=int(rng.integers(5, 40)),
        n_windows=int(rng.integers(2, 8)),
    )
    for a, b in itertools.pairwise(folds):
        assert a.test_end <= b.test_start
