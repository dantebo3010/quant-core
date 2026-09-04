"""Walk-forward and purged-K-fold index splitting for time-ordered data.

Ports the pure index-splitting logic buried inside
analysis_v2/backtesting/walk_forward.py::walk_forward_backtest (window
geometry) and ::purged_walk_forward_backtest (embargo + purge geometry) --
a Carve extraction (docs/migration/plan.md): both source functions fuse
this splitting arithmetic with running an actual backtest per fold, so the
splitting rule itself was never independently testable or reusable. See
docs/migration/inventory.md section 3, B13.

Every fold is returned as a :class:`~quant_core._results.SplitFold`
(half-open ``[start, end)`` integer position ranges) rather than a bare
tuple, since a leakage bug from swapping ``train_end``/``test_start`` is
exactly the mistake explicit field names exist to prevent.

``min_train``/``min_test`` (:func:`walk_forward_split`) and
``n_train``/``n_test``/``embargo`` (:func:`purged_kfold_split`) never have
defaults: these are the parameters that directly decide whether a fold
leaks future information into training, so inheriting an unexamined
default here is exactly the kind of silent decision the no-default
convention (docs/versioning.md section 7) exists to prevent.
"""

from __future__ import annotations

import numpy as np

from quant_core._results import SplitFold


def walk_forward_split(
    n: int,
    *,
    min_train: int,
    min_test: int,
    n_windows: int = 5,
    train_ratio: float = 0.7,
    expanding: bool = True,
) -> list[SplitFold]:
    """Split ``n`` time-ordered positions into contiguous walk-forward folds.

    ``n`` is divided into ``n_windows`` equal-width windows; within each
    window, the last ``test_len`` positions (at least ``min_test``, sized
    by ``1 - train_ratio`` of the window) become the test set and the rest
    become training. ``expanding=True`` (default) always trains from
    position 0; ``expanding=False`` trains only within the window (rolling).
    A window is skipped entirely if it cannot fit both ``min_train`` and
    ``min_test`` positions. No embargo or purge gap -- test starts exactly
    where train ends. Matches
    walk_forward.py::walk_forward_backtest's splitting logic.
    """
    window_edges = np.linspace(0, n, n_windows + 1, dtype=int)
    folds: list[SplitFold] = []

    for i in range(n_windows):
        window_start = int(window_edges[i])
        window_end = int(window_edges[i + 1])
        window_len = window_end - window_start

        if window_len < min_train + min_test:
            continue

        test_len = max(int(window_len * (1 - train_ratio)), min_test)
        test_len = min(test_len, window_len - min_train)
        if test_len < min_test or test_len <= 0:
            continue

        train_len = window_len - test_len
        if train_len < min_train:
            continue

        train_start = 0 if expanding else window_start
        train_end = window_end - test_len
        test_start = train_end
        test_end = window_end

        folds.append(SplitFold(train_start, train_end, test_start, test_end))

    return folds


def purged_kfold_split(
    n: int,
    *,
    n_train: int,
    n_test: int,
    embargo: int,
    n_splits: int = 5,
    purge: int = 0,
    expanding: bool = True,
) -> list[SplitFold]:
    """Split ``n`` time-ordered positions into purged, embargoed K folds.

    Train: ``[train_start, train_end - embargo)``.
    Test: ``[train_end + purge, train_end + purge + n_test)``.

    ``embargo`` removes the last ``embargo`` training positions immediately
    before the test set (preventing training labels computed from data
    that overlaps the test window). ``purge`` additionally offsets the
    test set's start past ``train_end`` (preventing test features that
    overlap unremoved training labels). ``expanding=True`` (default) grows
    the training window by ``n_test`` each fold, always starting at
    position 0; ``expanding=False`` uses a fixed-size rolling training
    window. A fold is skipped if there isn't room for it, or if fewer than
    10 training or 5 test positions would remain -- matching
    walk_forward.py::purged_walk_forward_backtest's splitting logic
    exactly (including those two hardcoded minimums).
    """
    folds: list[SplitFold] = []

    for window in range(n_splits):
        if expanding:
            train_start = 0
            train_end = n_train + window * n_test
            if train_end > n - n_test:
                continue
        else:
            train_start = window * n_test
            train_end = train_start + n_train
            if train_end + n_test > n:
                continue

        test_start = train_end + purge
        test_end = min(test_start + n_test, n)

        effective_train_end = train_end - embargo
        if effective_train_end <= train_start:
            continue

        if effective_train_end - train_start < 10 or test_end - test_start < 5:
            continue

        folds.append(SplitFold(train_start, effective_train_end, test_start, test_end))

    return folds
