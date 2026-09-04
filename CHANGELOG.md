# Changelog

## 0.1.0.dev0 (unreleased)

### Batch 5 — Technical indicators (`quant_core.indicators`)

Migrated from `analysis_v2/analysis_v2/indicators/indicators.py` per
[docs/migration/inventory.md](docs/migration/inventory.md) B5 and
[docs/migration/technical-spec.md](docs/migration/technical-spec.md) section 5.
54 functions across `moving.py`, `oscillator.py`, `trend.py`, `volatility.py`,
`channel.py`, `volume.py`, `candle.py`. 23 of them verified byte-for-byte
identical to the source implementation via differential tests
(`tests/differential/indicators/test_vs_analysis_v2.py`, requires
`ANALYSIS_V2_PATH`); the remainder are aliases or straightforward transforms
of already-verified functions.

**Numerical-semantics changes vs. the source** (none of these affect any
function that was differentially verified above — they only apply where the
signature itself changed):

- `parkinson_volatility`, `garman_klass_volatility`, `rogers_satchell_volatility`:
  the `annualize: bool = True` parameter (with a hardcoded `* sqrt(252)`) is
  replaced by a required keyword-only `periods_per_year: float | None`. Callers
  who previously got 252-annualized output by default must now pass
  `periods_per_year=252` explicitly; passing `None` yields the unannualized
  estimate. No default is provided — see docs/versioning.md section 7 and
  docs/migration/inventory.md's discussion of the nine hardcoded `252`s.
  **Who is affected**: any historical result that relied on the implicit
  default annualization.
- `atr_norm`: the source's related `* sqrt(252)` annualization on ATR-derived
  ratios is **not** reproduced. ATR normalized by price is already a ratio;
  re-annualizing it has no clear mathematical meaning. This is flagged as a
  known discrepancy from the source, not fixed during migration (extraction
  discipline forbids fixing bugs while characterizing behavior — see
  docs/migration/plan.md section 3, technique C). Recorded here for when it
  is revisited.
- `sortino_ratio`, `max_drawdown` (rolling form), `downside_risk`, `var_95`
  are intentionally **not** present in `quant_core.indicators` — they are
  performance/risk statistics, not indicators, and are deferred to Batch 2
  (`quant_core.evaluation`).
- `cross_up`, `cross_down` are deferred to Batch 7 (`quant_core.signals`) —
  they produce a direction, not an indicator value.
- All rolling-window functions require `window` (or `span`) as a
  keyword-only argument; no function accepts it positionally past the
  primary data argument.

No dependency other than `numpy` and `pandas` was introduced. TA-Lib is
referenced as a second oracle in the technical spec but is not installed in
this environment; those differential tests are written but will report
`SKIPPED` until the `oracle` extra environment provides it.

### Batch 1 — Cross-sectional operators (`quant_core.factors`)

Migrated per [docs/migration/inventory.md](docs/migration/inventory.md) B1.
Consolidates four independent source implementations
(`factors/cross_section_ops.py`, `indicators/kernels/cross_sectional.py`,
`core/preprocess.py`, `factors/expression/cross_sectional_ops.py`) that had
diverged on tie-breaking, `ddof`, zero-variance handling, and winsorization
method. `cross_rank` and `cross_zscore` (default settings) are differentially
verified exact matches against `analysis_v2.factors.cross_section_ops`.

**Numerical-semantics decisions** (all four sources disagreed; each is now
an explicit, no-default parameter rather than a silent choice):

- `winsorize(panel, *, method, ...)`: `method` has **no default**. The
  source split 8 ways between quantile-clip and MAD-based clipping, which
  give materially different results on heavy-tailed data (verified in
  `test_winsorize_quantile_vs_mad_differ_on_heavy_tail`). Callers must
  choose. The "mad" method's clip boundary formula
  (`median +/- n * MAD * 1.4826`) matches
  `factors/preprocess.py::winsorize_series` and the numba kernel exactly.
- `cross_zscore(panel, *, zero_variance, ...)`: default `"nan"`. Source
  behaviors on a zero-variance cross-section were NaN (cross_section_ops.py),
  a huge-but-finite value from dividing by `eps` (the numba kernel), and 0.0
  (`core/preprocess.py::standardize_panel`). All three are now selectable
  via `zero_variance="nan"|"zero"|"raise"`; the source's silent
  inconsistency is gone. **Who is affected**: any historical result computed
  on an all-equal or single-symbol cross-section, most plausibly a thinly
  covered date early in a factor's history.
- `cross_zscore(panel, *, ddof, ...)`: default `ddof=1` (pandas' own
  default; the numba kernel also used ddof=1, though some
  `cross_section_ops.py` call sites elsewhere used ddof=0).
- `cross_rank(panel, *, clip, ...)`: default `clip=None` (unclipped, matching
  `cross_rank`'s own source behavior). Passing `clip=(0.01, 0.99)` reproduces
  `safe_rank` exactly (differentially verified).
- `core/preprocess.py::standardize_panel` mutated its input DataFrame in
  place (`panel[col] = ...; return panel`), violating docs/api-design.md
  section 2. `cross_zscore` returns a new object; a "does not mutate input"
  test is included for every function in this batch.

`neutralize()` ports `factors/cross_section_ops.py::ind_neutralize`'s
per-date OLS-residual-against-industry-dummies algorithm unchanged,
including its (perhaps surprising) behavior of passing a row through
unmodified when fewer than 2 distinct industries are present, rather than
blanking it to NaN -- this is the source behavior, not a new decision, and
is covered by `test_neutralize_single_industry_passes_through_unchanged`.

Testing (48 new tests, 180 total in the suite):
- 19 unit tests covering hand-computed values, zero-variance policies,
  method-required/unknown-method errors, and non-mutation.
- 22 property tests: rank boundedness, permutation invariance, zscore
  shift/scale invariance, winsorize never widening the value range,
  winsorize preserving NaN positions.
- 4 differential tests against `analysis_v2.factors.cross_section_ops`,
  loaded via direct file import (`tests/differential/_oracles.py::
  require_analysis_v2_module`) to bypass that package's `__init__.py`
  dependency chain (pydantic, duckdb, ...) which is irrelevant to the leaf
  module under test.
- 7 golden anchors.

### Batch 2 — Return and performance statistics (`quant_core.evaluation`)

Migrated per [docs/migration/inventory.md](docs/migration/inventory.md) B2.
Consolidates `analysis_v2/core/metrics.py` and
`analysis_v2/evaluation/robustness/metrics_daily.py`, which disagreed on
the compounding convention for annualized return -- a real, material
difference (verified in `test_annualized_return_arithmetic_vs_geometric_differ`),
not a rounding-level one.

**Numerical-semantics decisions:**

- `annualized_return(returns, *, periods_per_year, method)`: `method` has
  **no default**. `"arithmetic"` is `mean(returns) * periods_per_year`
  (`core/metrics.py`); `"geometric"` is
  `(1+returns).prod() ** (periods_per_year/n) - 1`
  (`metrics_daily.py`). Both differentially verified exact matches against
  their respective sources.
- `max_drawdown(returns, *, method="geometric")`: `"geometric"` computes
  drawdown on compounded wealth (both sources' primary path);
  `"arithmetic"` on cumulative-summed returns (`core/metrics.py`'s
  alternate path). Both verified.
- `sharpe_ratio(..., method="arithmetic")`: `"arithmetic"` matches
  `core/metrics.py::sharpe_ratio` exactly (mean/std of per-period excess
  returns, then annualize the ratio). `"geometric"` matches
  `metrics_daily.py::compute_sharpe` (divide geometric annualized return by
  annualized volatility).
- **A ddof mismatch was caught by the differential harness, not by
  reading the source carefully enough the first time**: an initial port
  assumed both sources used population std (ddof=0) for volatility, since
  `core/metrics.py::annualized_vol` explicitly does
  (`np.std(...)`, ddof=0). But `metrics_daily.py::compute_annualized_vol`
  uses `returns.std()` -- pandas' *default* ddof=1, silently different from
  numpy's default. This was invisible in review and only surfaced as a
  ~0.5% numerical mismatch in
  `test_sharpe_geometric_matches_metrics_daily` and
  `test_sortino_matches_metrics_daily`. Fixed by hardcoding `ddof=1` inside
  `sharpe_ratio`'s `"geometric"` path and `sortino_ratio` (both port
  `metrics_daily.py` formulas specifically), while
  `annualized_volatility`'s own default stays `ddof=0` to match
  `core/metrics.py`. This is exactly the class of bug
  docs/migration/plan.md's differential-testing requirement exists to
  catch, and it worked as designed.
- `turnover()` ports `backtesting/metrics.py::calculate_turnover`
  unchanged. Differential test against that source is written but
  **skipped in this environment** -- reaching it via normal package import
  pulls in `analysis_v2.backtesting`'s full dependency chain
  (pydantic, duckdb, pyarrow, statsmodels, scikit-learn, ...), and its use
  of relative imports (`from ..backtesting.types import ...`) makes the
  direct-file-loading approach used elsewhere in this batch inapplicable.
  Confidence instead comes from a hand-computed unit test
  (`test_turnover_hand_computed`) reproducing the source formula by
  inspection.

`drawdown_series()` is new (not a direct port): returns a `DrawdownResult`
with the full drawdown path, trough date, and recovery time, since several
call sites in the source recomputed these ad hoc.

Testing (51 new tests, 231 total): 27 unit tests, 16 property tests
(drawdown non-positivity, win-rate boundedness, NAV monotonicity under
all-positive returns, return/price round-trip), 10 of 11 differential tests
passing against `core/metrics.py` and `metrics_daily.py` (1 skipped per
above), 8 golden anchors.

### Batch 3 — Cross-sectional IC (`quant_core.evaluation.ic`)

Migrated per [docs/migration/inventory.md](docs/migration/inventory.md) B3.
Consolidates `core/ic_core.py::cross_sectional_ic` and
`core/_ic_kernels.py::cross_sectional_ic_fast`, which disagreed on the
default minimum-observations threshold (5 vs. 10).

**Numerical-semantics decisions:**

- `cross_sectional_ic(..., *, min_observations)`: **no default**. The two
  sources disagreed (5 vs. 10); `test_cross_sectional_ic_min_stocks_default_mismatch_is_real`
  demonstrates they can produce different NaN patterns on the same panel.
- Rank IC is computed via `pandas.Series.rank()` + Pearson correlation on
  the ranks, **not** `scipy.stats.spearmanr` -- this keeps scipy out of the
  runtime dependency set (docs/migration/technical-spec.md section 2).
  `test_cross_sectional_ic_rank_matches_legacy_min_stocks_5` differentially
  verifies this reimplementation is exact, not approximate, against the
  scipy-based source on the same random panels.
- `ic_std` exposes `ddof` (default 1, pandas' own default) rather than
  hardcoding it, since Batch 1 and Batch 2 both found the source
  inconsistent about ddof elsewhere.

Not yet migrated (deferred, tracked for a future batch continuation):
`ic_significance`, `ic_half_life` (curve-fit-based, needs scipy as an
oracle even to design the interface), `ic_newey_west_tstat`,
`ic_confidence_interval`, `block_bootstrap_ic_test`. These belong to
Batch 4 (statistical significance and resampling) per
docs/migration/technical-spec.md and were intentionally left for that
batch rather than half-migrated here.

Testing (26 new tests, 257 total): 14 unit tests, 12 property tests
(IC boundedness in [-1,1], invariance to monotonic factor transforms since
rank correlation only depends on order, IC-IR sign matching mean sign),
6 differential tests against `core/ic_core.py` (all passing, including
the numpy-vs-scipy rank correlation equivalence check), 2 golden anchors.
