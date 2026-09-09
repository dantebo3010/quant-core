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


def _make_ohlc(n: int, *, seed: int = 0, holes: bool = False) -> pd.DataFrame:
    """Deterministic synthetic OHLC panel with a valid high>=low relationship."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=n)))
    open_ = close * (1 + rng.normal(0.0, 0.002, size=n))
    spread = np.abs(rng.normal(0.0, 0.01, size=n)) + 1e-4
    high = np.maximum(open_, close) * (1 + spread)
    low = np.minimum(open_, close) * (1 - spread)
    volume = rng.uniform(1e5, 1e6, size=n)
    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=dates
    )
    if holes:
        mask = rng.random(size=len(df)) < 0.1
        df.loc[mask, ["open", "high", "low", "close", "volume"]] = np.nan
    return df


@pytest.fixture
def ohlc_factory():
    """Returns a callable building a deterministic OHLCV DataFrame with a
    valid high >= max(open, close) >= min(open, close) >= low relationship.
    """
    return _make_ohlc


def _make_panel_ohlc(n_dates: int, n_symbols: int, *, seed: int = 0) -> dict[str, pd.DataFrame]:
    """Deterministic multi-symbol OHLCV panel: ``n_symbols`` independent
    :func:`_make_ohlc` single-symbol frames (each internally valid,
    high >= max(open, close) >= min(open, close) >= low), concatenated into
    one wide (date x symbol) panel per field, all five fields sharing the
    same DatetimeIndex and symbol columns."""
    symbols = [f"S{i:03d}" for i in range(n_symbols)]
    frames = [_make_ohlc(n_dates, seed=seed + i) for i in range(n_symbols)]
    return {
        field: pd.concat([frame[field] for frame in frames], axis=1, keys=symbols)
        for field in ("open", "high", "low", "close", "volume")
    }


@pytest.fixture
def panel_ohlc_factory():
    """Returns a callable building a deterministic multi-symbol OHLCV panel:
    ``make(n_dates, n_symbols, *, seed) -> {"open": DataFrame, "high": ...,
    "low": ..., "close": ..., "volume": ...}``, each date x symbol, every
    symbol internally OHLC-valid (see :func:`_make_ohlc`).
    """
    return _make_panel_ohlc


def _make_quarterly_panel(
    n_years: int, n_symbols: int, *, seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Deterministic synthetic China-A-share-style quarterly report panel.

    Report dates are the standard quarter-end months (Mar/Jun/Sep/Dec) for
    ``n_years`` consecutive years. ``discrete`` is each quarter's own
    (independently random, positive) contribution; ``cumulative`` is the
    within-fiscal-year running sum of ``discrete`` reset every Q1 -- the
    China A-share cumulative-reporting convention
    (docs/migration/factor-core-plan.md batch F4) -- so
    ``cumulative_to_quarterly(cumulative, is_period_start=is_q1)`` should
    recover ``discrete`` exactly. ``is_q1`` is True at every March row.
    """
    rng = np.random.default_rng(seed)
    month_days = {3: 31, 6: 30, 9: 30, 12: 31}
    dates = pd.DatetimeIndex(
        sorted(
            pd.Timestamp(year=2015 + y, month=m, day=d)
            for y in range(n_years)
            for m, d in month_days.items()
        )
    )
    symbols = [f"S{i:03d}" for i in range(n_symbols)]
    discrete = pd.DataFrame(
        rng.uniform(1.0, 10.0, size=(len(dates), n_symbols)), index=dates, columns=symbols
    )
    cumulative = discrete.groupby(dates.year).cumsum()
    is_q1 = pd.DataFrame(
        np.broadcast_to((dates.month == 3)[:, None], discrete.shape).copy(),
        index=dates,
        columns=symbols,
    )
    return discrete, cumulative, is_q1


@pytest.fixture
def quarterly_panel_factory():
    """Returns a callable building a deterministic quarterly report panel:
    ``make(n_years, n_symbols, *, seed) -> (discrete, cumulative, is_q1)``,
    each date x symbol -- see :func:`_make_quarterly_panel`.
    """
    return _make_quarterly_panel
