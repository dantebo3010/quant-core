"""Shared pytest fixtures: deterministic data factories used across all
domain test suites. See docs/migration/technical-spec.md section 4.2.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def _make_panel(
    n_dates: int,
    n_symbols: int,
    *,
    seed: int = 0,
    holes: bool = False,
    constant_cols: tuple[int, ...] = (),
    all_nan_rows: tuple[int, ...] = (),
    single_symbol_dates: tuple[int, ...] = (),
    duplicate_index: bool = False,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_dates)
    symbols = [f"S{i:03d}" for i in range(n_symbols)]
    data = rng.normal(size=(n_dates, n_symbols))

    for col in constant_cols:
        data[:, col] = 1.0

    df = pd.DataFrame(data, index=dates, columns=symbols)

    if holes:
        mask = rng.random(size=df.shape) < 0.1
        df = df.mask(mask)

    for row in all_nan_rows:
        df.iloc[row, :] = np.nan

    for row in single_symbol_dates:
        df.iloc[row, 1:] = np.nan

    if duplicate_index:
        df = pd.concat([df.iloc[[0]], df])

    return df


def _make_series(
    n: int,
    *,
    seed: int = 0,
    holes: bool = False,
    constant: bool = False,
    trend: float = 0.0,
) -> pd.Series:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    if constant:
        values = np.full(n, 10.0)
    else:
        values = 100.0 * np.exp(np.cumsum(rng.normal(trend, 0.01, size=n)))
    s = pd.Series(values, index=dates)
    if holes:
        mask = rng.random(size=n) < 0.1
        s = s.mask(mask)
    return s


@pytest.fixture
def panel_factory():
    """Returns a callable building deterministic wide (date x symbol) panels.

    Covers six required shapes per technical-spec.md 4.2: normal, holes,
    constant columns, all-NaN rows, single-symbol dates, duplicate index.
    """
    return _make_panel


@pytest.fixture
def series_factory():
    """Returns a callable building deterministic price/return series."""
    return _make_series


@pytest.fixture
def rng():
    return np.random.default_rng(20260904)
