"""Golden anchors for quant_core.signals.

Batch 18 admitted this module as a Tier 2 (semantic-convention) exception
under ADR-0006, which makes anchoring it more important than for a Tier 1
formula, not less: there is no textbook to fall back on if one of these
tie/priority/NaN conventions silently changes, only the frozen value here
and the docstring that explains it. Each fixture below is shaped to make
the documented convention visible in the frozen output rather than to
exercise a happy path.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core._results import AlphaOutput
from quant_core.signals.alpha import combine_alpha_outputs
from quant_core.signals.combination import combine_signals
from quant_core.signals.crossover import cross_above, cross_below
from quant_core.signals.holding import debounce_signal, hold_signal
from quant_core.signals.ranking import long_short_quantiles, top_k_signal
from quant_core.signals.threshold import threshold_signal
from tests.golden._harness import assert_golden

RTOL = 1e-10
ATOL = 1e-12


def test_golden_crossovers(series_factory):
    fast = series_factory(80, seed=1001)
    slow = fast.rolling(10).mean()
    assert_golden(
        "signals.cross_above",
        {"seed": 1001},
        cross_above(fast, slow).astype(float),
        rtol=RTOL,
        atol=ATOL,
    )
    assert_golden(
        "signals.cross_below",
        {"seed": 1001},
        cross_below(fast, slow).astype(float),
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_threshold_signal(series_factory):
    # fill_method=None is explicit here (not pandas' historical
    # 'pad' default) so a hole in the price series propagates as a NaN
    # return instead of silently padding through the missing price --
    # and so this fixture's holes stay a NaN return regardless of which
    # supported pandas version runs the test (pandas has carried a
    # deprecation warning on the implicit default since well before this
    # project's declared floor; leaving it implicit would make the test
    # itself pandas-version-dependent rather than quant_core).
    values = series_factory(60, seed=1002, holes=True).pct_change(fill_method=None)
    value = threshold_signal(values, lower=-0.01, upper=0.01)
    assert_golden("signals.threshold_signal", {"seed": 1002}, value, rtol=RTOL, atol=ATOL)


def test_golden_top_k_signal():
    # Two entries tie exactly at the k-th boundary: this is the fixture
    # that pins the documented ties="first" choice, which is what makes
    # top_k_signal return exactly k members.
    scores = pd.Series([3.0, 1.0, 2.0, 2.0, np.nan, 0.5], index=list("abcdef"))
    assert_golden(
        "signals.top_k_signal_long",
        {"scores": [3.0, 1.0, 2.0, 2.0, None, 0.5], "k": 3},
        top_k_signal(scores, 3).astype(float),
        rtol=RTOL,
        atol=ATOL,
    )
    assert_golden(
        "signals.top_k_signal_short",
        {"scores": [3.0, 1.0, 2.0, 2.0, None, 0.5], "k": 2},
        top_k_signal(scores, 2, long=False).astype(float),
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_long_short_quantiles():
    scores = pd.Series(np.arange(10, dtype=float), index=[f"s{i}" for i in range(10)])
    value = long_short_quantiles(scores, long_quantile=0.3, short_quantile=0.3)
    assert_golden("signals.long_short_quantiles", {"n": 10}, value, rtol=RTOL, atol=ATOL)


def test_golden_hold_signal_periods_and_exit_priority():
    index = pd.RangeIndex(12)
    entries = pd.Series([False] * 12, index=index)
    entries.iloc[[1, 3, 7]] = True
    exits = pd.Series([False] * 12, index=index)
    # Bar 7 carries a simultaneous entry and exit: the documented rule is
    # that the exit wins, so no position opens there.
    exits.iloc[[7, 9]] = True
    assert_golden(
        "signals.hold_signal_periods",
        {"entries": [1, 3, 7], "periods": 3},
        hold_signal(entries, periods=3).astype(float),
        rtol=RTOL,
        atol=ATOL,
    )
    assert_golden(
        "signals.hold_signal_exit_priority",
        {"entries": [1, 3, 7], "exits": [7, 9]},
        hold_signal(entries, exits=exits).astype(float),
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_debounce_signal():
    index = pd.RangeIndex(12)
    signal = pd.Series([False] * 12, index=index)
    signal.iloc[[0, 1, 2, 6, 7, 11]] = True
    assert_golden(
        "signals.debounce_signal",
        {"true_at": [0, 1, 2, 6, 7, 11], "min_gap": 4},
        debounce_signal(signal, min_gap=4).astype(float),
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_combine_signals():
    index = pd.RangeIndex(6)
    a = pd.Series([1.0, 1.0, -1.0, 0.0, -1.0, 1.0], index=index)
    b = pd.Series([1.0, -1.0, -1.0, 1.0, 0.0, -1.0], index=index)
    c = pd.Series([-1.0, 0.0, -1.0, 1.0, 1.0, -1.0], index=index)
    assert_golden(
        "signals.combine_signals_vote",
        {"weights": [1.0, 1.0, 1.0]},
        combine_signals([a, b, c], method="vote"),
        rtol=RTOL,
        atol=ATOL,
    )
    assert_golden(
        "signals.combine_signals_mean",
        {"weights": [2.0, 1.0, 1.0]},
        combine_signals([a, b, c], weights=[2.0, 1.0, 1.0], method="mean"),
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_combine_alpha_outputs():
    known_at = pd.Timestamp("2024-03-01 09:00", tz="Asia/Shanghai")
    outputs = [
        AlphaOutput(
            score=0.8,
            direction=1,
            horizon=5,
            confidence=0.9,
            known_at=known_at,
            valid_until=known_at + pd.Timedelta(days=5),
        ),
        AlphaOutput(
            score=0.5,
            direction=-1,
            horizon=5,
            confidence=0.4,
            known_at=known_at,
            valid_until=known_at + pd.Timedelta(days=5),
        ),
        AlphaOutput(
            score=0.2,
            direction=1,
            horizon=10,
            confidence=0.1,
            known_at=known_at,
            valid_until=known_at + pd.Timedelta(days=10),
        ),
    ]
    assert_golden(
        "signals.combine_alpha_outputs",
        {"n": 3},
        combine_alpha_outputs(outputs),
        rtol=RTOL,
        atol=ATOL,
    )
