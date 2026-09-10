"""Baseline timings for the known ``rolling(...).apply(..., raw=True)`` and
``panel.apply(..., axis=1)`` call sites: these delegate the per-window (or
per-row) computation back into Python once per position, which is
significantly slower than an operation pandas/numpy can vectorize in C --
`docs/quality.md`'s "known open numerical-semantics questions" note tracks
the *correctness* side of this project's open questions; this file tracks
the *performance* side, informationally, so a future vectorized rewrite has
something concrete to compare against.

Not run in CI (see .github/workflows/ci.yml): wall-clock timings are noisy
across shared CI runners and are only useful compared against a run on the
same machine. Run locally with:

    pytest tests/benchmark --benchmark-only -v

Each test times one function at the panel/series size defined in
conftest.py (hundreds of symbols, ~4 years of daily bars) -- large enough
for the per-window Python-callback overhead to dominate, matching the shape
of a real cross-sectional factor pipeline rather than the small hand-checked
samples in tests/unit and tests/golden.
"""

from __future__ import annotations

import pandas as pd

from quant_core.factors.cross_section import quantile_bucket, winsorize
from quant_core.factors.transforms import decay_linear, ts_product
from quant_core.indicators.ts_ops import ts_argmax, ts_rank

WINDOW = 20


def test_bench_ts_rank_series(benchmark, bench_series: pd.Series):
    benchmark(ts_rank, bench_series, window=WINDOW)


def test_bench_ts_rank_panel(benchmark, bench_panel: pd.DataFrame):
    benchmark(ts_rank, bench_panel, window=WINDOW)


def test_bench_ts_argmax_panel(benchmark, bench_panel: pd.DataFrame):
    benchmark(ts_argmax, bench_panel, window=WINDOW)


def test_bench_decay_linear_panel(benchmark, bench_panel: pd.DataFrame):
    benchmark(decay_linear, bench_panel, window=WINDOW)


def test_bench_ts_product_panel(benchmark, bench_panel: pd.DataFrame):
    benchmark(ts_product, bench_panel, window=WINDOW)


def test_bench_winsorize_quantile_panel(benchmark, bench_panel: pd.DataFrame):
    benchmark(winsorize, bench_panel, method="quantile")


def test_bench_winsorize_mad_panel(benchmark, bench_panel: pd.DataFrame):
    benchmark(winsorize, bench_panel, method="mad")


def test_bench_quantile_bucket_panel(benchmark, bench_panel: pd.DataFrame):
    benchmark(quantile_bucket, bench_panel, n_buckets=5)
