"""Golden anchors for quant_core.evaluation.splitting."""

from __future__ import annotations

from quant_core.evaluation.splitting import purged_kfold_split, walk_forward_split
from tests.golden._harness import assert_golden

RTOL = 1e-9
ATOL = 1e-12


def _flatten(folds):
    out = []
    for f in folds:
        out.extend([f.train_start, f.train_end, f.test_start, f.test_end])
    return out


def test_golden_walk_forward_split():
    folds = walk_forward_split(
        600, min_train=50, min_test=20, n_windows=5, train_ratio=0.65, expanding=True
    )
    assert_golden(
        "evaluation.walk_forward_split",
        {"n": 600, "min_train": 50, "min_test": 20, "n_windows": 5, "train_ratio": 0.65},
        [float(x) for x in _flatten(folds)],
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_purged_kfold_split():
    folds = purged_kfold_split(
        800, n_train=70, n_test=30, embargo=7, purge=3, n_splits=5, expanding=True
    )
    assert_golden(
        "evaluation.purged_kfold_split",
        {"n": 800, "n_train": 70, "n_test": 30, "embargo": 7, "purge": 3, "n_splits": 5},
        [float(x) for x in _flatten(folds)],
        rtol=RTOL,
        atol=ATOL,
    )
