"""Differential tests for the remaining quant_core.factors 'none'-oracle
functions: neutralize() against statsmodels' own OLS (already an oracle
dependency for other modules), the rest against independent hand-derived
formulas where no third-party library computes the same quantity under
any name.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.factors.combine import combine_factors
from quant_core.factors.construction import value_ratio
from quant_core.factors.cross_section import demean, quantile_bucket
from quant_core.factors.group_ops import group_vector_neut
from quant_core.factors.neutralize import neutralize
from tests.differential._oracles import require


@pytest.fixture
def statsmodels_api():
    return require("statsmodels.api", "statsmodels")


def _panel(seed: int, n_dates: int = 20, n_symbols: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_dates)
    symbols = [f"S{i:03d}" for i in range(n_symbols)]
    return pd.DataFrame(rng.normal(size=(n_dates, n_symbols)), index=dates, columns=symbols)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_neutralize_matches_statsmodels_ols_per_date(statsmodels_api, seed):
    panel = _panel(seed)
    rng = np.random.default_rng(seed + 100)
    industries = rng.choice(["A", "B", "C"], size=panel.shape[1])
    industry = pd.Series(industries, index=panel.columns)

    ours = neutralize(panel, industry=industry, min_group_size=1)

    ranked = panel.rank(axis=1, pct=True)
    dummies = pd.get_dummies(industry).astype(float)  # one-hot, no intercept
    for date in panel.index:
        y = ranked.loc[date].to_numpy()
        X = dummies.reindex(ranked.columns).to_numpy()
        model = statsmodels_api.OLS(y, X).fit()
        resid_ref = model.resid
        np.testing.assert_allclose(ours.loc[date].to_numpy(), resid_ref, rtol=1e-8, atol=1e-9)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_demean_matches_manual_groupby_formula(seed):
    panel = _panel(seed)
    rng = np.random.default_rng(seed + 200)
    groups = pd.Series(
        rng.choice(["tech", "energy", "finance"], size=panel.shape[1]), index=panel.columns
    )

    ours = demean(panel, by=groups)

    ref = panel.copy()
    for date in panel.index:
        row = panel.loc[date]
        group_means = row.groupby(groups).transform("mean")
        ref.loc[date] = row - group_means
    np.testing.assert_allclose(
        ours.to_numpy(), ref.to_numpy(), rtol=1e-10, atol=1e-12, equal_nan=True
    )


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_quantile_bucket_matches_manual_qcut_formula(seed):
    panel = _panel(seed)
    n_buckets = 4
    ours = quantile_bucket(panel, n_buckets=n_buckets)

    ref = panel.apply(
        lambda row: (
            pd.qcut(row.rank(method="first"), n_buckets, labels=False)
            if row.notna().sum() >= n_buckets
            else pd.Series(np.nan, index=row.index)
        ),
        axis=1,
    )
    np.testing.assert_allclose(
        ours.to_numpy(dtype=float), ref.to_numpy(dtype=float), equal_nan=True
    )


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_value_ratio_matches_manual_formula(seed):
    rng = np.random.default_rng(seed)
    n = pd.Series(rng.normal(10, 2, size=50))
    d = pd.Series(rng.normal(5, 2, size=50))
    d.iloc[0] = 0.0

    ours_nan = value_ratio(n, d, zero_denominator="nan")
    ref_nan = n / d.replace(0, np.nan)
    np.testing.assert_allclose(ours_nan.to_numpy(), ref_nan.to_numpy(), equal_nan=True)

    ours_zero = value_ratio(n, d, zero_denominator="zero")
    ref_zero = (n / d.replace(0, np.nan)).fillna(0.0)
    np.testing.assert_allclose(ours_zero.to_numpy(), ref_zero.to_numpy())


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_combine_factors_matches_manual_weighted_sum(seed):
    rng = np.random.default_rng(seed)
    a = pd.Series(rng.normal(size=40))
    b = pd.Series(rng.normal(size=40))
    c = pd.Series(rng.normal(size=40))
    weights = {"a": 2.0, "b": 1.0, "c": 0.5}

    ours = combine_factors({"a": a, "b": b, "c": c}, weights=weights, normalize=True)
    total = sum(weights.values())
    ref = sum(weights[k] / total * v for k, v in {"a": a, "b": b, "c": c}.items())
    np.testing.assert_allclose(ours.to_numpy(), ref.to_numpy(), rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_group_vector_neut_matches_manual_two_step_formula(seed):
    rng = np.random.default_rng(seed)
    n = 60
    y = pd.Series(rng.normal(size=n))
    x = pd.Series(rng.normal(size=n))
    group = pd.Series(rng.choice(["g1", "g2", "g3"], size=n))

    ours = group_vector_neut(y, x, group=group)

    # Step 1: no-intercept least-squares projection residual, via
    # np.linalg.lstsq -- an independent numerical path from whatever
    # closed-form quant_core's own vector_neut computes internally.
    beta = np.linalg.lstsq(x.to_numpy().reshape(-1, 1), y.to_numpy(), rcond=None)[0][0]
    step1 = y - beta * x
    # Step 2: subtract each group's mean of the residual.
    ref = step1 - step1.groupby(group).transform("mean")

    np.testing.assert_allclose(ours.to_numpy(), ref.to_numpy(), rtol=1e-9, atol=1e-11)
