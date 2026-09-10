"""Fixtures shared by tests/benchmark/*.

Deliberately separate from tests/conftest.py's factories: benchmark inputs
need to be large enough that a real cost difference shows up in wall-clock
time, which the correctness-oriented fixtures (tests/conftest.py) are not
sized for.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

N_DATES = 1000
N_SYMBOLS = 200


@pytest.fixture(scope="module")
def bench_panel() -> pd.DataFrame:
    """A (date x symbol) panel roughly the shape a real cross-sectional
    factor pipeline runs against: hundreds of symbols, several years of
    daily bars. Fixed seed -- these numbers are never asserted on, only
    timed, but a fixed seed keeps repeated local runs comparable.
    """
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2016-01-04", periods=N_DATES)
    symbols = [f"S{i:04d}" for i in range(N_SYMBOLS)]
    data = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, size=(N_DATES, N_SYMBOLS)), axis=0))
    return pd.DataFrame(data, index=dates, columns=symbols)


@pytest.fixture(scope="module")
def bench_series(bench_panel: pd.DataFrame) -> pd.Series:
    return bench_panel.iloc[:, 0]
