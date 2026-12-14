# Large-Panel Performance Benchmarks

This page records reproducible throughput measurements for core `quant-core`
operators on a realistic institutional research panel:

- **Panel dimensions**: `2,500 trading days × 5,000 securities = 12,500,000 float64 cells` (~10 years of full-market daily data)
- **Runtime**: Pure Python 3.11 + NumPy 2.1 + pandas 2.2 (zero C extensions beyond NumPy/pandas, zero Numba/Rust)

## Measured Throughput (2,500 × 5,000 Panel)

| Operator | Parameters | Wall Time | Throughput | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `factors.cross_zscore` | `ddof=1` | 2.811 s | 4.45 M cells/s | Vectorized row mean/std |
| `factors.winsorize` | `method="quantile"`, `limits=(0.01, 0.01)` | 3.779 s | 3.31 M cells/s | Vectorized `np.nanquantile` + clip |
| `evaluation.cross_sectional_ic` | `method="pearson"`, `min_observations=10` | 6.689 s | 1.87 M cells/s | Vectorized masked `einsum` (4.6× faster than row-loop) |
| `backtest.backtest_weights` | `lag=1` | 6.915 s | 1.81 M cells/s | Vectorized portfolio returns & NAV |
| `indicators.qlib_mean` | `window=20` | 7.256 s | 1.72 M cells/s | Axis-polymorphic rolling mean |
| `indicators.qlib_std` | `window=20` | 7.332 s | 1.70 M cells/s | Axis-polymorphic rolling std |
| `indicators.sma` | `window=20` | 7.512 s | 1.66 M cells/s | Rolling simple moving average |
| `factors.winsorize` | `method="mad"`, `mad_n=3.0` | 10.259 s | 1.22 M cells/s | Vectorized `np.nanmedian` (3.0× faster than `DataFrame.apply`) |
| `factors.cross_rank` | `method="average"` | 18.654 s | 0.67 M cells/s | Dominated by pandas row-wise tie-aware ranking |
| `factors.quantile_bucket` | `n_buckets=5` | 5.617 s | 2.23 M cells/s | Vectorized `argsort` + cached `qcut` bins |
| `evaluation.cross_sectional_ic` | `method="rank"`, `min_observations=10` | 15.245 s | 0.82 M cells/s | Tie-free NumPy `argsort` rank + vectorized `einsum` (2.9× faster) |

## Design Note

`quant-core` prioritizes **zero silent semantic traps** and **bit-reproducible
golden anchors** over premature native-extension complexity. Pure NumPy
vectorization handles 12.5M-cell research panels in seconds while keeping the
distribution a single pure-Python wheel (`numpy` + `pandas` only). Optional
accelerated backends (Numba / Rust) remain drop-in candidates behind the same
frozen public API and golden test suite.
