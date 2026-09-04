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
