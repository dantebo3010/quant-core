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
