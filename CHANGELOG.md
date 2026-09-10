# Changelog

All notable changes to `quant-core` are documented here, organized by
release and, within a release, by the three change categories defined in
[docs/versioning.md](docs/versioning.md): interface changes, numerical-
semantics changes, and implementation changes. This file follows the
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) convention at the
level of "what changed and who is affected"; the batch-by-batch build
history with full implementation detail lives in
[docs/development-log.md](docs/development-log.md).

A **numerical-semantics change** (same input, different output -- including
a bug fix) is always called out explicitly with what changed, why, who is
affected, and what to do, per docs/versioning.md section 4. Everything else
here is an interface or implementation change and carries no such warning.

## [Unreleased]

Nothing has been tagged yet; `0.1.0.dev0` is still pre-release. See
[docs/roadmap.md](docs/roadmap.md) for what "1.0.0" is gated on.

### Added

Eleven domain modules plus `attribution`, each a set of stateless functions
and immutable result objects (no I/O, no hidden state -- see
[AGENTS.md](AGENTS.md)):

- **`timeseries`** -- alignment, point-in-time joins, calendars, a
  survivorship-aware universe, and split/dividend adjustment.
- **`indicators`** -- rolling operators and technical indicators, all
  axis-polymorphic (`f(panel)[col] == f(panel[col])` for every column).
- **`factors`** -- construction primitives (momentum, reversal, realized
  volatility, Amihud illiquidity, value ratios), cross-sectional processing
  (rank/zscore/winsorize/bucket), neutralization, and report-period
  arithmetic (TTM, YoY, quarterly).
- **`signals`** -- crossovers, thresholds, ranking-based long/short
  selection, holding-period and debounce logic, and an `AlphaOutput`
  combination contract.
- **`evaluation`** -- IC family, benchmark-relative statistics, drawdown and
  performance ratios, significance tests (deflated Sharpe, PBO, permutation),
  and walk-forward/purged-K-fold splitting.
- **`risk`** -- EWMA/Newey-West/eigenfactor covariance estimation,
  Ledoit-Wolf shrinkage, exposure, and risk contribution.
- **`portfolio`** -- expected returns (historical/EWMA/Black-Litterman),
  score-to-weight conventions (rank/zscore/softmax, each named explicitly
  rather than one ambiguous default), constrained and cost-aware
  optimization, HRP, and volatility targeting.
- **`execution`** -- rebalance sizing, lot rounding, ADV participation
  limits, and Almgren-Chriss-style impact/cost models.
- **`accounting`** -- average-cost-basis ledger state transitions (fills,
  dividends, splits) and mark-to-market valuation.
- **`backtest`** -- vectorized rebalance backtesting with drift between
  rebalances, an event-fold primitive for custom event-driven backtests, and
  vectorized/event-driven path reconciliation.
- **`market_rules`** -- price-limit, suspension, T+N settlement, and
  board-lot tradability rules (differentially verified against
  `short-alpha-admission`).
- **`attribution`** -- Brinson and factor-return attribution (Tier 1,
  independently verified against `analysis_v2`).

**Stability note**: `signals`, `accounting`, `market_rules`, and `backtest`
were admitted as an explicit, documented exception to the project's usual
two-real-consumer bar (see [docs/roadmap.md](docs/roadmap.md)); their
tie-break/NaN/conflict conventions are recorded and anchored but not yet
cross-checked against a second independent real consumer. `investment-platform`
and `factor-portfolio-engine` are registered real consumers for parts of the
API (`docs/migration/catalog.yaml`, verified in CI rather than merely
claimed).

### Fixed

- **pandas floor corrected from `>=2.1` to `>=2.2,<3`.** `2.1` was never
  actually a working floor: `backtest.vectorized.rebalance_backtest`'s
  documented `"ME"`/`"YE"` frequency aliases (chosen over the deprecated
  `"M"`/`"A"` spelling) do not exist before pandas 2.2 and raise
  `ValueError` outright. Caught by adding a real "install the declared
  floor and run the suite" CI job (`constraints/minimum-deps.txt`) instead
  of only ever testing whatever pip resolves as latest. The new `<3` upper
  bound is deliberate too -- see the "known open numerical-semantics
  questions" note in [docs/quality.md](docs/quality.md) about
  `Series.pct_change()`'s implicit `fill_method`.
- Eight boundary-condition bugs across `signals`/`accounting`/`timeseries`/
  `portfolio`/`backtest` found while adding an end-to-end pipeline test (full
  list in [docs/development-log.md](docs/development-log.md), Batch 20).
- Internal `.fillna(False).astype(bool)` calls in
  `indicators.ts_ops.bars_since`/`bars_since_count` and
  `signals.holding.hold_signal` rewritten as
  `.where(condition.notna(), False)` -- byte-identical output (verified
  against unchanged golden anchors), but the old form triggers a pandas
  `FutureWarning` about an implicit object-dtype downcast that is slated
  for removal. Implementation change (patch-level), not a numerical-
  semantics change.
- `risk.covariance`'s internal `.values` accesses changed to `.to_numpy()`
  (identical output; `.values` is pandas' discouraged spelling).
- `portfolio.hrp`'s internal dict-comprehension-over-`None` changed to
  `dict.fromkeys(...)` (identical output).
- Three internal `zip()` calls (`_validate.require_aligned`,
  `factors.combine.combine_factors`, plus two test helpers) now pass
  `strict=True`. In every case the paired sequences are already guaranteed
  equal-length by construction, so this changes no observed output for any
  currently-valid call; it turns a future length-mismatch bug into an
  immediate `ValueError` instead of a silent truncation.

### Known open numerical-semantics questions

Not fixed in this round -- tracked so they are not lost, per
[docs/quality.md](docs/quality.md#已知的开放数值语义问题):

- `evaluation.performance.simple_returns`, `evaluation.benchmark`, and
  `backtest.vectorized.rebalance_backtest` all call `Series.pct_change()`
  without pinning `fill_method`. On a price panel with missing values, their
  output today depends on pandas' current (soon to change) default rather
  than on a `quant_core`-chosen convention. Pinning it explicitly is itself a
  numerical-semantics change and needs its own major-version-scoped
  evaluation, not a silent fix bundled into infrastructure work.
- `evaluation.significance.split_bootstrap_overfit_probability`'s
  `probability` field does not appear to measure what its name promises --
  found while adding this function's own oracle test (see "Batch 30" below
  and [docs/numerical-comparison.md](docs/numerical-comparison.md)). Its
  null-case expectation is ~0.25, not ~0.5, and it stays near that same
  ~0.25 even for an enormous, unambiguous IS-vs-OOS gap. Not fixed here:
  redefining what the field measures is its own numerical-semantics change.

### Batch 30 — public oracle coverage for 84 of the 97 `oracle: none` functions

`docs/migration/catalog.yaml` recorded 97 public functions with no coded
oracle at all. This batch installed TA-Lib, empyrical-reloaded, and
statsmodels as real (not merely declared) oracles, added a `manual` oracle
label for functions no third-party library computes under any name
(checked instead against an independently hand-derived reference,
computed via a mechanically different code path), and wrote a coded
differential test for every function where an independent expected result
exists per [ADR-0006](docs/decisions/0006-admission-tiers.md)'s
deterministic-Tier-1 bar:

- **`indicators`** (22/22): TA-Lib for 14 (`true_range`, `atr_norm`, `sma`,
  `hhv`, `llv`, `boll_width`, `dmi`, plus a second public confirmation of
  the already-oracled `atr`); the published Parkinson/Garman-Klass/
  Rogers-Satchell formulas for the 3 volatility estimators; independent
  hand-derived formulas for the remaining 5.
- **`evaluation`** (12/12): empyrical for 7 (`simple_returns`,
  `cumulative_nav`, `drawdown_series`, `log_returns`, `capture_ratios`,
  `treynor_ratio`, `max_consecutive_losses`); hand-derived/invariant checks
  for 5 (`ic_positive_ratio`, `ic_summary`, `block_bootstrap_mean`, and the
  two PBO-family functions -- see the findings below).
- **`factors`** (7/7): statsmodels OLS for `neutralize` (closing a
  previously-unverified claim from Batch 15); hand-derived formulas for
  the other 6.
- **`risk`** (4/4), **`timeseries`** (5/5), **`accounting`** (7/7): all
  hand-derived (linear algebra, calendar/split/dividend arithmetic,
  bookkeeping identities given the module's fixed average-cost
  convention).
- **`portfolio`** (14/14): closed-form KKT/tangency-portfolio solutions
  (independently derived via `np.linalg.inv`/`solve`, wide bounds so the
  QP/SOCP box constraint doesn't bind) for the 5 cvxpy-based optimizers;
  `risk_budget_weights` checked against its own first-order condition
  (fractional risk contribution equals target budget) rather than
  re-running its coordinate descent; hand-derived formulas for the
  remaining 8, including the Black-Litterman posterior.
- **`execution`** (5/7), **`market_rules`** (4/6), **`backtest`** (3/5),
  **`signals`** (2/9): the genuinely Tier-1 mechanical algorithms within
  these otherwise Tier-2 modules (sizing/lot-rounding arithmetic,
  calendar/interval lookups, the deterministic half of `backtest`,
  `cross_above`/`cross_below`), each hand-derived.

**13 entries stay `oracle: none` deliberately** -- genuine Tier-2 semantic
conventions (tie-breaks, entry/exit priority, NaN policy) where ADR-0006's
bar is two real consumers, not a formula; see
[docs/numerical-comparison.md](docs/numerical-comparison.md) for the full
list and reasoning.

**Real divergences found and documented, not silently fixed**: `true_range`/
`atr` disagree with TA-Lib at bar 0 by a boundary convention, which then
decays geometrically through `atr`'s warm-up (fully explained, not just
observed); `boll_width` differs from TA-Lib's `BBANDS` by a constant
population-vs-sample-stddev factor; `dmi` differs from TA-Lib during
warm-up because of a different Wilder-smoothing seed; `capture_ratios`
uses a genuinely different aggregation method than empyrical's
`up_capture`/`down_capture`, not a mere convention tweak; `simple_returns`
matches empyrical's values but not its shape; `close_location_value` is
not the textbook Chaikin CLV formula (an exact affine reparameterization
of it, not a different quantity); and
`split_bootstrap_overfit_probability`'s `probability` field appears
insensitive to the actual severity of IS-vs-OOS degradation (see "Known
open numerical-semantics questions" above). Full detail, measured
magnitudes, and reproduction instructions in
[docs/numerical-comparison.md](docs/numerical-comparison.md).

## Governance and infrastructure (this round, no numerical-semantics impact)

Not a version-relevant change in the sense above -- recorded because it
changes how the project can be used and contributed to, not what any
function returns:

- `LICENSE` (MIT) and complete PyPI-facing `pyproject.toml` metadata
  (classifiers, keywords, project URLs, `authors`).
- English `README.md` as the primary entry point, `README.zh-CN.md`
  preserved and cross-linked; every other prose doc remains Chinese for now
  (noted explicitly in the README rather than left implicit).
- CI: a real Python x numpy/pandas version matrix (`test` job) including an
  explicit "install the declared floor and run everything" check, a `mypy`
  gate, an expanded `ruff` lint rule set (import sorting, pyupgrade,
  bugbear, numpy- and pandas-specific rules) plus `ruff format --check`,
  and workflow-level `permissions: contents: read` / `concurrency`
  cancellation. Turning on `ruff format --check` required actually running
  `ruff format` across the tree first -- most of this change's line count
  is that mechanical reformatting (line-wrapped call arguments, quote
  normalization; verified whitespace-only by re-running the full test
  suite, `mypy`, and the API/catalog snapshots after formatting, all
  unchanged), not new logic. The handful of accompanying real one-line
  fixes (two `== False` comparisons, `zip(..., strict=True)`, `.values` ->
  `.to_numpy()`, a dict comprehension, one intentional `noqa`) are listed
  under "Fixed" above.
- `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, issue/PR templates,
  and a `.pre-commit-config.yaml` mirroring CI's fast checks.
- This file split from a single 2000+ line batch log into this user-facing
  summary plus [docs/development-log.md](docs/development-log.md).
- `mkdocs`/`mkdocstrings` API-reference site scaffold: `mkdocs.yml` at the
  repo root reuses the existing `docs/` tree as-is and adds
  `docs/reference/*.md` (one page per domain module, auto-generated from
  docstrings). Build locally with `pip install -e ".[docs]"` then
  `mkdocs serve`; CI's `docs-build` job smoke-checks that it builds. Not
  yet deployed anywhere (no GitHub Pages target configured).
- `tests/benchmark/`: `pytest-benchmark` baselines for the rolling
  `.apply(..., raw=True)` call sites already flagged as a performance
  candidate, informational only (not a CI gate).

---

Full batch-by-batch history (B0 through B29, one section per development
batch with the reasoning behind each decision) is preserved in
[docs/development-log.md](docs/development-log.md).
