"""Differential tests for quant_core.evaluation._stats against scipy.

These are the load-bearing tests for this batch: every significance-test
function built on top of _stats depends on these being numerically exact
to a tight tolerance, since scipy itself is not a runtime dependency of
quant_core and cannot be relied on to double-check production behavior.
"""

from __future__ import annotations

import numpy as np
import pytest

from quant_core.evaluation._stats import normal_cdf, normal_ppf, t_cdf, t_sf
from tests.differential._oracles import require


def test_normal_cdf_matches_scipy():
    scipy_stats = require("scipy.stats")
    xs = np.linspace(-5, 5, 101)
    ours = np.array([normal_cdf(x) for x in xs])
    theirs = scipy_stats.norm.cdf(xs)
    np.testing.assert_allclose(ours, theirs, rtol=1e-12, atol=1e-14)


def test_normal_ppf_matches_scipy():
    scipy_stats = require("scipy.stats")
    ps = np.linspace(0.001, 0.999, 101)
    ours = np.array([normal_ppf(p) for p in ps])
    theirs = scipy_stats.norm.ppf(ps)
    np.testing.assert_allclose(ours, theirs, rtol=1e-8, atol=1e-9)


def test_normal_ppf_is_inverse_of_normal_cdf():
    for x in [-3.0, -1.0, -0.1, 0.0, 0.1, 1.0, 3.0]:
        p = normal_cdf(x)
        assert normal_ppf(p) == pytest.approx(x, abs=1e-6)


@pytest.mark.parametrize("df", [1, 2, 5, 10, 30, 100])
def test_t_cdf_matches_scipy(df):
    scipy_stats = require("scipy.stats")
    xs = np.linspace(-6, 6, 61)
    ours = np.array([t_cdf(x, df=df) for x in xs])
    theirs = scipy_stats.t.cdf(xs, df=df)
    np.testing.assert_allclose(ours, theirs, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("df", [1, 5, 20])
def test_t_sf_matches_scipy(df):
    scipy_stats = require("scipy.stats")
    xs = np.linspace(-6, 6, 61)
    ours = np.array([t_sf(x, df=df) for x in xs])
    theirs = scipy_stats.t.sf(xs, df=df)
    np.testing.assert_allclose(ours, theirs, rtol=1e-9, atol=1e-10)


def test_t_cdf_converges_to_normal_cdf_for_large_df():
    scipy_stats = require("scipy.stats")
    xs = np.linspace(-4, 4, 41)
    t_vals = np.array([t_cdf(x, df=100000) for x in xs])
    normal_vals = scipy_stats.norm.cdf(xs)
    np.testing.assert_allclose(t_vals, normal_vals, atol=1e-4)
