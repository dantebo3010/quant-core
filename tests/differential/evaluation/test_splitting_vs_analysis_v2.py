"""Differential tests against the splitting logic embedded in
analysis_v2/backtesting/walk_forward.py::walk_forward_backtest and
::purged_walk_forward_backtest -- the B13 oracle sources. Both source
functions are Carve extractions (the fold arithmetic is fused with running
an actual backtest per fold), so these tests drive the real source
functions with a stub ``backtest_fn`` that just records which integer
positions it was called with, then compares those positions against
quant_core's standalone splitters.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core._results import SplitFold
from quant_core.evaluation.splitting import purged_kfold_split, walk_forward_split
from tests.differential._oracles import require_analysis_v2_dotted


@pytest.fixture
def wf_module():
    return require_analysis_v2_dotted("analysis_v2.backtesting.walk_forward")


@pytest.fixture
def types_module():
    return require_analysis_v2_dotted("analysis_v2.core.types")


def _make_ohlcv_factor(n):
    idx = pd.RangeIndex(n)
    ohlcv = pd.DataFrame({"close": np.linspace(100, 200, n)}, index=idx)
    factor = pd.Series(np.arange(n, dtype=float), index=idx)
    return ohlcv, factor


class _StubResult:
    total_return = 0.01
    annual_return = 0.01
    sharpe_ratio = 0.5
    max_drawdown = -0.01
    volatility = 0.02


def _stub_backtest_fn(ohlcv=None, factor=None, **_kwargs):
    return _StubResult()


@pytest.mark.parametrize(
    "n,n_windows,train_ratio,min_train_days,min_test_days,expanding",
    [
        (300, 4, 0.7, 40, 15, True),
        (300, 4, 0.7, 40, 15, False),
        (500, 5, 0.6, 60, 20, True),
        (100, 1, 0.7, 20, 10, True),
    ],
)
def test_walk_forward_split_matches_source_fold_boundaries(
    wf_module, n, n_windows, train_ratio, min_train_days, min_test_days, expanding
):
    ohlcv, factor = _make_ohlcv_factor(n)
    config = wf_module.WalkForwardConfig(
        n_windows=n_windows,
        train_ratio=train_ratio,
        min_train_days=min_train_days,
        min_test_days=min_test_days,
        expanding=expanding,
    )
    result = wf_module.walk_forward_backtest(ohlcv, factor, config, _stub_backtest_fn)
    want = [
        SplitFold(w["train_start"], w["train_end"], w["test_start"], w["test_end"])
        for w in result.window_results
    ]
    got = walk_forward_split(
        n,
        min_train=min_train_days,
        min_test=min_test_days,
        n_windows=n_windows,
        train_ratio=train_ratio,
        expanding=expanding,
    )
    assert got == want


@pytest.mark.parametrize(
    "n,n_splits,n_train,n_test,embargo,purge,expanding",
    [
        (500, 4, 60, 25, 5, 0, True),
        (500, 4, 60, 25, 5, 3, True),
        (1000, 5, 80, 30, 10, 5, False),
        (300, 2, 50, 20, 0, 0, True),
    ],
)
def test_purged_kfold_split_matches_source_fold_boundaries(
    wf_module, types_module, n, n_splits, n_train, n_test, embargo, purge, expanding
):
    ohlcv, factor = _make_ohlcv_factor(n)
    calls: list[tuple[str, int, int]] = []

    def recording_backtest_fn(ohlcv=None, factor=None, factor_name="", **_kwargs):
        kind = "train" if factor_name.startswith("train") else "test"
        positions = ohlcv.index.to_numpy()
        calls.append((kind, int(positions.min()), int(positions.max()) + 1))
        return _StubResult()

    config = types_module.PurgedWalkForwardConfig(
        n_splits=n_splits,
        n_train=n_train,
        n_test=n_test,
        embargo=embargo,
        purge=purge,
        expanding=expanding,
    )
    wf_module.purged_walk_forward_backtest(ohlcv, factor, config, recording_backtest_fn)

    want = [
        SplitFold(tr_s, tr_e, te_s, te_e)
        for (tr_kind, tr_s, tr_e), (te_kind, te_s, te_e) in zip(
            calls[0::2], calls[1::2], strict=True
        )
    ]
    got = purged_kfold_split(
        n,
        n_train=n_train,
        n_test=n_test,
        embargo=embargo,
        purge=purge,
        n_splits=n_splits,
        expanding=expanding,
    )
    assert got == want
