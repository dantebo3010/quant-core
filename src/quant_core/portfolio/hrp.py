"""Hierarchical Risk Parity (Lopez de Prado, "Building Diversified
Portfolios that Outperform Out-of-Sample", 2016): allocate weights via
hierarchical clustering of the correlation structure, rather than
inverting the covariance matrix directly -- more robust to estimation
error than :func:`quant_core.portfolio.optimization.minimum_variance_weights`
when the covariance estimate itself is noisy (many assets, short history).

This is Tier 1 under ADR-0006 despite living in `portfolio` alongside the
Batch 18 exception-admitted modules: HRP is a specific, published
algorithm with one correct implementation, not a business convention --
no consumer evidence is needed for it, only an independent reference
result. The clustering step is pure NumPy (single-linkage agglomerative
clustering implemented directly, O(n^3)) rather than importing
``scipy.cluster.hierarchy.linkage``, so this stays usable without the
optional ``oracle``/``solver`` extras; ``scipy`` is only used to
cross-check this implementation in ``tests/differential``.
"""

from __future__ import annotations

import numpy as np

from quant_core._results import OptimizationResult


def _cluster_order(distance: np.ndarray) -> list[int]:
    """Leaf order from single-linkage agglomerative clustering of a
    distance matrix, matching the order scipy's
    ``dendrogram(linkage(..., method="single"))["leaves"]`` would give
    for the same input (verified in tests/differential).
    """
    n = distance.shape[0]
    members: dict[int, list[int]] = {i: [i] for i in range(n)}
    children: dict[int, tuple[int, int] | None] = {i: None for i in range(n)}
    pair_distance = {(i, j): float(distance[i, j]) for i in range(n) for j in range(i + 1, n)}
    alive = set(range(n))
    next_id = n

    while len(alive) > 1:
        best_pair = min(
            ((a, b) for idx_a, a in enumerate(alive) for b in list(alive)[idx_a + 1 :]),
            key=lambda pair: pair_distance[(min(pair), max(pair))],
        )
        a, b = best_pair
        merged_id = next_id
        next_id += 1
        members[merged_id] = members[a] + members[b]
        children[merged_id] = (a, b)
        alive.discard(a)
        alive.discard(b)
        for c in alive:
            key_a = (min(a, c), max(a, c))
            key_b = (min(b, c), max(b, c))
            pair_distance[(min(merged_id, c), max(merged_id, c))] = min(
                pair_distance[key_a], pair_distance[key_b]
            )
        alive.add(merged_id)

    root = next(iter(alive))

    def leaves(node: int) -> list[int]:
        pair = children[node]
        if pair is None:
            return [node]
        return leaves(pair[0]) + leaves(pair[1])

    return leaves(root)


def _cluster_variance(covariance: np.ndarray, indices: list[int]) -> float:
    sub_cov = covariance[np.ix_(indices, indices)]
    inv_var = 1.0 / np.diag(sub_cov)
    weights = inv_var / inv_var.sum()
    return float(weights @ sub_cov @ weights)


def hierarchical_risk_parity_weights(covariance: np.ndarray) -> OptimizationResult:
    """HRP weights: quasi-diagonalize assets by single-linkage clustering
    on their correlation distance (``sqrt(0.5*(1 - corr))``, the standard
    HRP distance metric), then allocate top-down via recursive bisection
    -- each split gets weight inversely proportional to its
    inverse-variance-weighted cluster variance.

    Long-only, always feasible (no optimizer to fail to converge), and
    does not need the ``solver`` extra. ``objective_value`` is the
    resulting portfolio variance; ``iterations`` and ``converged`` are
    always ``0``/``True`` since there is no iterative solve to report on.

    Raises
    ------
    ValueError
        If ``covariance`` is not a square 2D array, or has a non-positive
        diagonal entry (needed for the correlation and inverse-variance
        calculations).
    """
    sigma = np.asarray(covariance, dtype=float)
    if sigma.ndim != 2 or sigma.shape[0] != sigma.shape[1]:
        raise ValueError(f"covariance must be a square 2D array, got shape {sigma.shape}")
    n = sigma.shape[0]
    diag = np.diag(sigma)
    if np.any(diag <= 0):
        raise ValueError(
            "hierarchical_risk_parity_weights: covariance diagonal must be strictly positive"
        )

    if n == 1:
        weights = np.array([1.0])
        return OptimizationResult(
            weights=weights, objective_value=float(sigma[0, 0]), converged=True, iterations=0
        )

    std = np.sqrt(diag)
    corr = sigma / np.outer(std, std)
    corr = np.clip(corr, -1.0, 1.0)
    distance = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, None))
    np.fill_diagonal(distance, 0.0)

    order = _cluster_order(distance)
    weights = np.ones(n)
    clusters = [order]
    while any(len(c) > 1 for c in clusters):
        next_clusters = []
        for cluster in clusters:
            if len(cluster) <= 1:
                next_clusters.append(cluster)
                continue
            mid = len(cluster) // 2
            left, right = cluster[:mid], cluster[mid:]
            var_left = _cluster_variance(sigma, left)
            var_right = _cluster_variance(sigma, right)
            alpha = 1.0 - var_left / (var_left + var_right)
            for i in left:
                weights[i] *= alpha
            for i in right:
                weights[i] *= 1.0 - alpha
            next_clusters.append(left)
            next_clusters.append(right)
        clusters = next_clusters

    objective_value = float(weights @ sigma @ weights)
    return OptimizationResult(
        weights=weights, objective_value=objective_value, converged=True, iterations=0
    )
