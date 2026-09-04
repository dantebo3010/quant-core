"""Sanity checks for the shared data factories themselves."""

from __future__ import annotations

import numpy as np


def test_panel_factory_shapes(panel_factory):
    df = panel_factory(10, 5, seed=1)
    assert df.shape == (10, 5)
    assert df.isna().sum().sum() == 0


def test_panel_factory_holes(panel_factory):
    df = panel_factory(50, 10, seed=1, holes=True)
    assert df.isna().sum().sum() > 0


def test_panel_factory_constant_cols(panel_factory):
    df = panel_factory(10, 5, seed=1, constant_cols=(0, 2))
    assert (df.iloc[:, 0] == 1.0).all()
    assert (df.iloc[:, 2] == 1.0).all()


def test_panel_factory_all_nan_rows(panel_factory):
    df = panel_factory(10, 5, seed=1, all_nan_rows=(3,))
    assert df.iloc[3].isna().all()


def test_panel_factory_single_symbol_dates(panel_factory):
    df = panel_factory(10, 5, seed=1, single_symbol_dates=(2,))
    assert df.iloc[2].notna().sum() == 1


def test_panel_factory_duplicate_index(panel_factory):
    df = panel_factory(10, 5, seed=1, duplicate_index=True)
    assert df.index.duplicated().any()


def test_series_factory_deterministic(series_factory):
    a = series_factory(20, seed=5)
    b = series_factory(20, seed=5)
    np.testing.assert_array_equal(a.to_numpy(), b.to_numpy())


def test_series_factory_constant(series_factory):
    s = series_factory(10, constant=True)
    assert (s == s.iloc[0]).all()
