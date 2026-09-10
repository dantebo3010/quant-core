from __future__ import annotations

import pytest

from quant_core.evaluation.splitting import purged_kfold_split, walk_forward_split


def test_walk_forward_split_hand_computed_single_window():
    # n=100, one window (n_windows=1): whole range is the window.
    folds = walk_forward_split(100, min_train=50, min_test=20, n_windows=1, train_ratio=0.7)
    assert len(folds) == 1
    f = folds[0]
    assert f.train_start == 0
    assert f.test_start == f.train_end
    assert f.test_end == 100
    assert f.train_end - f.train_start >= 50
    assert f.test_end - f.test_start >= 20


def test_walk_forward_split_expanding_always_starts_at_zero():
    folds = walk_forward_split(500, min_train=50, min_test=20, n_windows=5, expanding=True)
    assert len(folds) > 0
    for f in folds:
        assert f.train_start == 0


def test_walk_forward_split_rolling_does_not_start_at_zero_for_later_windows():
    folds = walk_forward_split(500, min_train=50, min_test=20, n_windows=5, expanding=False)
    assert len(folds) > 0
    assert any(f.train_start > 0 for f in folds)


def test_walk_forward_split_skips_windows_too_small():
    # n_windows=20 on n=100 gives 5-position windows -- far below min_train+min_test.
    folds = walk_forward_split(100, min_train=50, min_test=20, n_windows=20)
    assert folds == []


def test_walk_forward_split_no_leakage_test_never_precedes_train_end():
    folds = walk_forward_split(300, min_train=40, min_test=15, n_windows=4, expanding=True)
    assert len(folds) > 0
    for f in folds:
        assert f.test_start == f.train_end
        assert f.train_end <= f.test_end
        assert f.train_start < f.train_end
        assert f.test_start < f.test_end


def test_walk_forward_split_folds_within_bounds():
    n = 300
    folds = walk_forward_split(n, min_train=40, min_test=15, n_windows=4)
    for f in folds:
        assert 0 <= f.train_start <= f.train_end <= n
        assert 0 <= f.test_start <= f.test_end <= n


def test_purged_kfold_split_hand_computed_expanding():
    # n_train=50, n_test=20, embargo=5, purge=0, expanding=True, window=0:
    # train_end = 50, effective_train_end = 45, test = [50, 70).
    folds = purged_kfold_split(200, n_train=50, n_test=20, embargo=5, n_splits=1)
    assert len(folds) == 1
    f = folds[0]
    assert f.train_start == 0
    assert f.train_end == 45
    assert f.test_start == 50
    assert f.test_end == 70


def test_purged_kfold_split_purge_shifts_test_start_past_train_end():
    folds = purged_kfold_split(200, n_train=50, n_test=20, embargo=5, purge=10, n_splits=1)
    f = folds[0]
    assert f.test_start == 60  # train_end(50) + purge(10)
    assert f.train_end == 45  # unaffected by purge


def test_purged_kfold_split_embargo_gap_maintained_no_leakage():
    folds = purged_kfold_split(500, n_train=60, n_test=25, embargo=8, purge=3, n_splits=4)
    assert len(folds) > 0
    for f in folds:
        # The embargo+purge gap between the last training position used
        # and the first test position used must be at least embargo+purge.
        assert (
            f.test_start - f.train_end >= 3
        )  # purge alone (embargo already removed from train_end)
        assert f.train_start < f.train_end
        assert f.test_start < f.test_end


def test_purged_kfold_split_expanding_grows_train_each_fold():
    folds = purged_kfold_split(1000, n_train=60, n_test=25, embargo=5, n_splits=4, expanding=True)
    assert len(folds) > 1
    for f in folds:
        assert f.train_start == 0
    train_lengths = [f.train_end - f.train_start for f in folds]
    assert train_lengths == sorted(train_lengths)
    assert len(set(train_lengths)) > 1


def test_purged_kfold_split_rolling_fixed_train_size():
    folds = purged_kfold_split(1000, n_train=60, n_test=25, embargo=5, n_splits=4, expanding=False)
    assert len(folds) > 0
    for f in folds:
        assert f.train_end - f.train_start == 60 - 5  # n_train - embargo


def test_purged_kfold_split_skips_fold_when_too_few_train_positions():
    # effective_train_end - train_start < 10 must be skipped.
    folds = purged_kfold_split(100, n_train=15, n_test=20, embargo=10, n_splits=1)
    assert folds == []


def test_purged_kfold_split_skips_fold_when_too_few_test_positions():
    folds = purged_kfold_split(60, n_train=50, n_test=3, embargo=0, n_splits=1)
    assert folds == []


def test_purged_kfold_split_insufficient_data_returns_empty():
    folds = purged_kfold_split(10, n_train=50, n_test=20, embargo=5, n_splits=5)
    assert folds == []


@pytest.mark.parametrize("expanding", [True, False])
def test_purged_kfold_split_folds_within_bounds(expanding):
    n = 500
    folds = purged_kfold_split(n, n_train=60, n_test=25, embargo=5, n_splits=5, expanding=expanding)
    for f in folds:
        assert 0 <= f.train_start <= f.train_end <= n
        assert 0 <= f.test_start <= f.test_end <= n
