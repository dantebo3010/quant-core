"""Brinson-Hood-Beebower performance attribution: decomposing portfolio
excess return over a benchmark into allocation, selection, and
interaction effects.

Ports the deterministic core of analysis_v2/backtesting/attribution.py::
brinson_attribution (Brinson, Hood & Beebower 1986) -- the per-period,
per-group effect formulas and their mean-based aggregation are a fixed
textbook decomposition, not a business convention. The source's
DataFrame date/column intersection-and-alignment plumbing is not ported:
this module takes already-aligned ``(n_periods, n_groups)`` numpy arrays,
matching this package's numpy-first convention (align with
pandas -- kept out of quant_core -- before calling).
"""

from __future__ import annotations

import numpy as np

from quant_core._results import BrinsonAttributionResult


def brinson_attribution(
    portfolio_weights: np.ndarray,
    benchmark_weights: np.ndarray,
    portfolio_returns: np.ndarray,
    benchmark_returns: np.ndarray,
) -> BrinsonAttributionResult:
    """Brinson-Hood-Beebower attribution over ``(n_periods, n_groups)``
    weight/return matrices (groups are typically sectors or industries).

    Per-period, per-group effects: ``allocation = (pw - bw) * br``,
    ``selection = bw * (pr - br)``, ``interaction = (pw - bw) * (pr -
    br)``. Each is summed across groups per period, then averaged across
    periods, matching analysis_v2/backtesting/attribution.py::
    brinson_attribution's per-period-mean aggregation exactly.
    ``total_return`` (mean portfolio return minus mean benchmark return)
    equals ``allocation_return + selection_return + interaction_return``
    up to floating-point tolerance -- the decomposition's defining
    identity.

    All four inputs must share the same ``(n_periods, n_groups)`` shape.

    Raises
    ------
    ValueError
        If the four inputs' shapes disagree, are not 2D, or are empty.
    """
    pw = np.asarray(portfolio_weights, dtype=float)
    bw = np.asarray(benchmark_weights, dtype=float)
    pr = np.asarray(portfolio_returns, dtype=float)
    br = np.asarray(benchmark_returns, dtype=float)
    shapes = {pw.shape, bw.shape, pr.shape, br.shape}
    if len(shapes) != 1:
        raise ValueError(
            f"portfolio/benchmark weights and returns must share one shape, got {shapes}"
        )
    if pw.ndim != 2 or pw.shape[0] == 0 or pw.shape[1] == 0:
        raise ValueError(
            f"inputs must be non-empty 2D (n_periods, n_groups) arrays, got shape {pw.shape}"
        )

    active = pw - bw
    active_return = pr - br
    allocation = active * br
    selection = bw * active_return
    interaction = active * active_return

    portfolio_total_return = float((pw * pr).sum(axis=1).mean())
    benchmark_total_return = float((bw * br).sum(axis=1).mean())

    return BrinsonAttributionResult(
        total_return=portfolio_total_return - benchmark_total_return,
        allocation_return=float(allocation.sum(axis=1).mean()),
        selection_return=float(selection.sum(axis=1).mean()),
        interaction_return=float(interaction.sum(axis=1).mean()),
        allocation_by_group=allocation.mean(axis=0),
        selection_by_group=selection.mean(axis=0),
        interaction_by_group=interaction.mean(axis=0),
    )
