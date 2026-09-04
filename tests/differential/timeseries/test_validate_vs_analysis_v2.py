"""Differential tests against analysis_v2/core/store/quality_gate.py's
private ``_check_*`` functions and analysis_v2/data_quality/
comparator.py::compare_field -- the B10 oracle sources. Each test drives
the actual source function (via its public ``QualityIssue`` list
side-channel, or directly) and compares against quant_core's ported
primitive. See docs/migration/inventory.md section 3, B10.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.timeseries.validate import (
    date_range_mask,
    duplicate_key_mask,
    field_discrepancy,
    null_key_mask,
    null_ratio,
    unit_sanity_mask,
    validate_ohlc,
)
from tests.differential._oracles import require_analysis_v2_dotted, require_analysis_v2_module


@pytest.fixture
def quality_gate():
    return require_analysis_v2_module("analysis_v2/core/store/quality_gate.py")


@pytest.fixture
def comparator():
    return require_analysis_v2_dotted("analysis_v2.data_quality.comparator")


def _issue_count(issues, check_name):
    return sum(issue.count for issue in issues if issue.check == check_name)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_validate_ohlc_matches_source(quality_gate, seed):
    rng = np.random.default_rng(seed)
    n = 200
    df = pd.DataFrame(
        {
            "open": rng.uniform(1, 100, size=n),
            "high": rng.uniform(1, 100, size=n),
            "low": rng.uniform(1, 100, size=n),
            "close": rng.uniform(-5, 100, size=n),
        }
    )
    got = validate_ohlc(df["open"], df["high"], df["low"], df["close"])

    issues = []
    quality_gate._check_ohlc(df, issues)
    want_inconsistent = _issue_count(issues, "ohlc_inconsistent")
    want_nonpositive = _issue_count(issues, "nonpositive_price")

    assert got["n_inconsistent"] == want_inconsistent
    assert got["n_nonpositive"] == want_nonpositive


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_null_and_duplicate_key_mask_matches_source(quality_gate, seed):
    rng = np.random.default_rng(seed)
    n = 100
    a = rng.integers(0, 20, size=n).astype(float)
    a[rng.choice(n, size=10, replace=False)] = np.nan
    b = rng.integers(0, 5, size=n)
    df = pd.DataFrame({"a": a, "b": b})

    got_null = null_key_mask(df, ["a", "b"])
    got_dup = duplicate_key_mask(df, ["a", "b"])

    issues = []
    quality_gate._check_pk(df, ["a", "b"], issues)
    want_n_null = _issue_count(issues, "pk_null")
    want_n_dup = _issue_count(issues, "pk_duplicate")

    assert int(got_null.sum()) == want_n_null
    assert int(got_dup.sum()) == want_n_dup


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_null_ratio_matches_source(quality_gate, seed):
    rng = np.random.default_rng(seed)
    n = 100
    values = rng.normal(size=n)
    mask = rng.random(n) < 0.85  # deliberately high, to trip the > 0.8 threshold sometimes
    series = pd.Series(np.where(mask, np.nan, values))
    df = pd.DataFrame({"close": series})

    got = null_ratio(series)

    issues = []
    quality_gate._check_null_ratio(df, None, issues)
    high_null_issues = [i for i in issues if i.check == "high_null_ratio"]
    is_flagged_by_source = len(high_null_issues) > 0

    assert (got > 0.8) == is_flagged_by_source


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_date_range_mask_matches_source(quality_gate, seed):
    rng = np.random.default_rng(seed)
    n = 100
    base = pd.Timestamp("2010-01-01")
    dates = base + pd.to_timedelta(rng.integers(-15000, 8000, size=n), unit="D")
    df = pd.DataFrame({"date": dates})

    min_date = pd.Timestamp("1990-01-01")
    tomorrow = pd.Timestamp.now().normalize() + pd.Timedelta(days=1)
    got = date_range_mask(df["date"], min_date=min_date, max_date=tomorrow)

    issues = []
    quality_gate._check_date_range(df, issues)
    want_total = _issue_count(issues, "date_out_of_range")

    assert int(got.sum()) == want_total


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_unit_sanity_mask_matches_source_predicate(quality_gate, seed):
    rng = np.random.default_rng(seed)
    n = 100
    values = pd.Series(rng.uniform(-2, 5, size=n))
    got = unit_sanity_mask(values, floor=1.0)

    df = pd.DataFrame({"amount": values})
    issues = []
    quality_gate._check_unit_sanity(df, issues)
    # The source only reports if > 5% of rows are affected; reproduce
    # that same reporting threshold here to compare like for like,
    # since unit_sanity_mask itself is the per-row predicate only.
    n_bad = int(got.sum())
    is_flagged_by_source = len(issues) > 0
    assert (n_bad > n * 0.05) == is_flagged_by_source


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_field_discrepancy_matches_source(comparator, seed):
    rng = np.random.default_rng(seed)
    rule = comparator.FieldRule(abs_tol=0.01, rel_tol=0.005)
    for _ in range(20):
        a = float(rng.uniform(-100, 100)) if rng.random() > 0.1 else float("nan")
        b = float(rng.uniform(-100, 100)) if rng.random() > 0.1 else float("nan")
        got = field_discrepancy(a, b, abs_tol=0.01, rel_tol=0.005)
        want = comparator.compare_field(a, b, rule)
        np.testing.assert_allclose(got[:2], want[:2], equal_nan=True)
        assert got[2] == want[2]
