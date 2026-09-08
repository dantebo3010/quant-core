"""Differential test: quant_core.portfolio.hrp's pure-NumPy single-linkage
clustering order against scipy.cluster.hierarchy's reference
implementation, on the same correlation-distance matrix HRP uses.
"""

from __future__ import annotations

import numpy as np
import pytest

from quant_core.portfolio.hrp import _cluster_order

scipy_hierarchy = pytest.importorskip("scipy.cluster.hierarchy")
scipy_spatial = pytest.importorskip("scipy.spatial.distance")


def _distance_matrix(seed, n):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n * 5))
    sigma = np.cov(a)
    std = np.sqrt(np.diag(sigma))
    corr = np.clip(sigma / np.outer(std, std), -1.0, 1.0)
    distance = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, None))
    np.fill_diagonal(distance, 0.0)
    return distance


@pytest.mark.parametrize("n", [2, 3, 5, 8, 15])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_cluster_order_matches_scipy_single_linkage(seed, n):
    distance = _distance_matrix(seed, n)
    condensed = scipy_spatial.squareform(distance, checks=False)
    linkage = scipy_hierarchy.linkage(condensed, method="single")
    want = scipy_hierarchy.dendrogram(linkage, no_plot=True)["leaves"]
    got = _cluster_order(distance)
    assert got == want
