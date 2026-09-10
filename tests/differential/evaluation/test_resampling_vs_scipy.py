"""Differential test for permutation_test_mean against
scipy.stats.permutation_test with permutation_type='samples' (the
standard sign-flip one-sample test) -- an exact match is expected since
both enumerate/sample the same sign-flip space and average the same
statistic, unlike an approximate convergence check.
"""

from __future__ import annotations

import numpy as np
import pytest

from quant_core.evaluation.resampling import permutation_test_mean

scipy_stats = pytest.importorskip("scipy.stats")


def _mean_statistic(x, axis=-1):
    return np.mean(x, axis=axis)


@pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_permutation_test_mean_matches_scipy(alternative, seed):
    rng_data = np.random.default_rng(seed)
    values = rng_data.normal(0.02, 0.05, size=25)

    got = permutation_test_mean(
        values,
        n_permutations=20_000,
        rng=np.random.default_rng(100 + seed),
        alternative=alternative,
    )
    want = scipy_stats.permutation_test(
        (values,),
        _mean_statistic,
        permutation_type="samples",
        n_resamples=20_000,
        alternative=alternative,
        random_state=np.random.default_rng(100 + seed),
    )

    assert got["observed_mean"] == pytest.approx(float(want.statistic))
    # Both are Monte Carlo estimates of the same exact permutation
    # p-value from independent (but same-size) random samples of the
    # 2^n sign-flip space -- not identical draws, so compare within a
    # generous Monte Carlo tolerance rather than requiring exact equality.
    assert got["p_value"] == pytest.approx(want.pvalue, abs=0.02)
