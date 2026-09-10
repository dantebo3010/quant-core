# Numerical comparison: quant-core vs. public libraries

This document is the output of one differential-testing pass (Batch 31):
taking the 97 public functions `docs/migration/catalog.yaml` recorded as
`oracle: none` and, for each one where an independent expected result
exists (per [ADR-0006](decisions/0006-admission-tiers.md)'s deterministic
bar), wiring up that oracle as a real, executed, coded test under
`tests/differential/` -- not just asserting a match, but reporting what
was actually found, including several real divergences.

**Result: 84 of 97 entries (87%) now have a coded, executed oracle.** The
remaining 13 are genuine Tier-2 semantic conventions (documented below)
where ADR-0006 itself says a formula oracle does not apply -- forcing one
onto them would misrepresent what the ADR asks for.

## Libraries and versions used

| Library | Version | Used for |
|---|---|---|
| [TA-Lib](https://github.com/TA-Lib/ta-lib-python) | 0.7.1 | `quant_core.indicators` (the C reference implementation the technical-analysis industry treats as canonical) |
| [empyrical-reloaded](https://github.com/stefan-jansen/empyrical-reloaded) | 0.5.12 | `quant_core.evaluation` (Quantopian's original performance-statistics library, maintained fork; imports as `empyrical`) |
| statsmodels | 0.15.0 | `quant_core.factors.neutralize` (OLS) |
| numpy, pandas | 2.4.6, 2.3.3 | every "manual" (independently hand-derived) oracle below |

`pandas-ta` was evaluated and **not used**: its only PyPI releases compatible
with this environment's Python require Python >=3.12 in prerelease form
only, and its last stable release predates several pandas API removals it
depends on -- installing it reliably was not possible in this pass. TA-Lib
and empyrical cover the same ground for the functions that matter here.

## What "manual" means, and why it counts

`docs/migration/catalog.yaml`'s `oracle: manual` label (introduced in this
batch) means an independent hand-derived reference implementation --
written from the function's own docstring formula via a **mechanically
different computational path** than quant_core's own code (e.g. an
explicit per-row Python loop instead of a vectorized rolling window; a
different order of array operations; `np.linalg.lstsq` instead of a closed
form) -- not a second call into the same code. This is what ADR-0006's
"确定型只需独立预期结果" (a deterministic computation just needs an
independent expected result) asks for when no third-party library computes
the exact same quantity under any name, which turned out to be most
functions here: candlestick ratios, portfolio scoring transforms, ledger
arithmetic, and calendar/interval lookups are all real, unambiguous
formulas that nobody packages as a named library function.

## Real divergences found

These are the findings worth a reader's attention -- cases where "quant_core
disagrees with a public library" turned out to be true, and why, rather
than a bug to silently fix or paper over. Each is anchored by a coded test
under `tests/differential/`, not asserted here without evidence.

### 1. `true_range` / `atr`: a one-bar boundary convention, not a formula difference

True range needs a previous close; bar 0 doesn't have one. TA-Lib's
`TRANGE` leaves bar 0 as `NaN`; quant_core's `true_range` falls back to
that bar's own high-low range. From bar 1 onward the two match to float
precision.

That one-bar difference then feeds `atr`'s Wilder-smoothing seed window
(one value earlier in quant_core than in TA-Lib), producing a real,
non-negligible warm-up divergence -- **not a constant offset**: it decays
geometrically with the shared `alpha=1/window` recursion. Measured on a
120-bar fixture (`window=7`): ~0.23 absolute difference right after
warm-up, ~1.4e-7 by bar 100, ~7e-9 (float noise) by bar 119. Feeding
`atr()` a `true_range` series with bar 0 forced to `NaN` (TA-Lib's
convention) reproduces TA-Lib's `ATR` to float64 precision at **every**
point, confirming the recursion itself is identical code -- only the
boundary convention differs.
(`tests/differential/indicators/test_indicators_vs_talib.py`)

### 2. `boll_width` vs. `talib.BBANDS`: population vs. sample standard deviation

TA-Lib's Bollinger Bands use a population (`ddof=0`) stddev; quant_core's
`boll`/`boll_width` use pandas' `rolling().std()` default, sample
(`ddof=1`). The two band widths are related by the exact constant
`sqrt(N/(N-1))` for a fully-populated window -- confirmed by applying that
correction and getting a match to `1e-6`. Neither convention is wrong;
TA-Lib documents its default explicitly.

### 3. `dmi`/`adx` vs. `talib.PLUS_DI`/`MINUS_DI`: a different Wilder-smoothing seed

quant_core's `adx()` smooths `+DM`/`-DM`/`TR` with a plain
`ewm(alpha=1/window, adjust=False)` from bar 0 -- **not** the "seed with an
unweighted mean of the first `window` values" convention its own `atr()`
function (two functions above it, same file) uses. The transient decays
geometrically like finding #1: real divergence (>1.0 in absolute terms)
in the first `2*window` bars, converged to `1e-4` by ten window-lengths in.

### 4. `capture_ratios` vs. `empyrical.up_capture`/`down_capture`: different aggregation methods, not a convention tweak

quant_core sums strategy/benchmark returns on the up/down-masked subset
(`sum(strategy)/sum(benchmark)`). empyrical's `capture()` instead
geometrically compounds each masked subset via `annual_return` and
**fixed-annualizes by 252 regardless of how many rows are in the masked
subset**. These are not related by a constant factor -- confirmed
divergent by >0.05 absolute on a realistic fixture, not merely "doesn't
match to float precision."
(`tests/differential/evaluation/test_performance_vs_empyrical.py`)

### 5. `simple_returns` vs. `empyrical.simple_returns`: same values, different shape

Per-bar values match exactly. Shapes don't: empyrical's
`simple_returns()` drops the necessarily-`NaN` leading row
(`prices.pct_change().iloc[1:]`, length `n-1`); quant_core's keeps it as
an explicit `NaN` (length `n`, same index as the input). A caller relying
on either library's shape convention for the other misaligns every
downstream index by one row.

### 6. `close_location_value`: not the textbook Chaikin CLV

The technical-analysis literature's "Close Location Value" (the term
Chaikin Money Flow's money-flow-multiplier step is usually cited under)
is `((close-low)-(high-close))/(high-low)`, ranging `[-1, 1]`. quant_core's
`close_location_value`, exactly as its own docstring says (`[0, 1]`),
computes `(close-low)/(high-low)` instead -- the raw stochastic `%K`
position. The two are an exact affine reparameterization of each other
(`chaikin_clv = 2*ours - 1`), so it's a range-convention difference, not a
different underlying quantity -- but a caller who knows "CLV" only from
the Chaikin literature would get a different number than expected.
(`tests/differential/indicators/test_indicators_vs_manual_formula.py`)

### 7. `split_bootstrap_overfit_probability`: the headline finding of this pass

This function's `probability` field appears **not to measure what its name
promises**. Its definition independently bootstraps IS against IS's own
realized mean and OOS against OOS's own realized mean -- never IS against
OOS directly. Each side is individually a ~50% event under a symmetric-ish
sampling distribution, and the two are statistically independent, so the
null-case expectation is the **product**, ~0.25 -- not the ~0.5 the name
suggests. Measured: ~0.248 (std 0.013) over 10 null-case trials.

More significantly: constructing an extreme, unambiguous degradation (IS
mean 0.05 vs. OOS mean -0.9, tight variance, effectively zero
distributional overlap) still gives `probability` ≈ 0.259 -- **statistically
indistinguishable from the null case**. `oos_value_drop`/`oos_value_decay`
in the same return dict do correctly and sensitively track the actual gap
(0.90 / ~190 respectively in that extreme case) and may be the more
trustworthy fields today. Not fixed in this pass -- changing what
`probability` measures is a numerical-semantics change needing its own
major-version-scoped evaluation, tracked in
[docs/quality.md](quality.md#已知的开放数值语义问题) and
`docs/migration/catalog.yaml`'s entry for this function.
(`tests/differential/evaluation/test_resampling_significance_vs_manual.py`)

### 8. `probability_of_backtest_overfitting`: a documented tie-breaking edge case

The paper's (Bailey et al. 2015) intended "no true skill difference"
sanity check (PBO ≈ 0.5) holds when strategies are independent noise draws
from the same distribution (measured: mean 0.53 over 30 trials). It does
**not** hold for a stricter, degenerate construction -- literally identical
performance columns across every strategy, which forces an exact rank tie
(`logit == 0.0`) on every split; this implementation's `logit <= 0.0`
convention counts an exact tie as "overfit" every time, giving `PBO == 1.0`
deterministically. Not a bug: this input (byte-identical strategies) is
vanishingly unlikely with real, continuous performance data, and the
convention is a defensible way to resolve an otherwise-undefined boundary.

## Coverage by module

| Module | Entries checked | Oracle used |
|---|---|---|
| `indicators` | 22/22 | TA-Lib (14), published formulas (Parkinson/Garman-Klass/Rogers-Satchell, 3), manual (5) |
| `evaluation` | 12/12 | empyrical (7), manual (5, including the PBO-family invariant checks) |
| `factors` | 7/7 | statsmodels (1, `neutralize`), manual (6) |
| `risk` | 4/4 | manual (element-by-element linear algebra) |
| `timeseries` | 5/5 | manual (calendar/interval/adjustment formulas) |
| `portfolio` | 14/14 | closed-form KKT solutions (5 cvxpy-based optimizers), manual (9) |
| `accounting` | 7/7 | manual (bookkeeping arithmetic, given the module's fixed average-cost convention) |
| `execution` | 5/7 | manual (sizing/liquidity arithmetic) |
| `market_rules` | 4/6 | manual (calendar/interval lookups) |
| `backtest` | 3/5 | manual (the deterministic half: `fold_events`, `compare_paths`, `reconcile_vectorized_and_event_results`) |
| `signals` | 2/9 | manual (`cross_above`/`cross_below` only -- see below) |

## The 13 entries left as `oracle: none`, and why

These are genuine Tier-2 semantic conventions under
[ADR-0006](decisions/0006-admission-tiers.md): each one picks a specific,
documented answer to a question with more than one defensible answer (a
tie-break rule, an entry/exit priority, a NaN policy, a narrowed reading of
an ambiguous domain-doc candidate signature) rather than computing a
formula with one correct value. ADR-0004/ADR-0006's bar for this tier is
**two real downstream consumers**, not an independent formula -- inventing
one here would misrepresent what these functions actually are. Each
already carries its own docstring/catalog note naming the specific
convention chosen:

- `signals.threshold.threshold_signal`, `signals.ranking.top_k_signal`,
  `signals.ranking.long_short_quantiles`, `signals.holding.hold_signal`,
  `signals.holding.debounce_signal`, `signals.combination.combine_signals`,
  `signals.alpha.combine_alpha_outputs` -- tie-break, priority, and NaN
  conventions the module docstring calls out as deliberate exceptions to
  the two-consumer bar (see `docs/roadmap.md`).
- `execution.fills.fill_at_price`, `execution.fills.participation_fill` --
  a deliberately narrowed reading of an ambiguous domain-doc candidate
  signature (own catalog note).
- `market_rules.tradability.tradable_mask`,
  `market_rules.settlement.sellable_quantity` -- exchange-specific
  tradability rules (A-share T+1, board-specific limits); `tradable_mask`
  delegates entirely to `is_buyable`/`is_sellable`, which already have a
  private-repo differential oracle (`short-alpha-admission`) noted
  separately in the catalog.
- `backtest.vectorized.backtest_weights`,
  `backtest.vectorized.rebalance_backtest` -- explicit lag and turnover
  conventions (own catalog notes), composing already-oracled building
  blocks (`cumulative_nav`, now empyrical-verified) rather than computing
  a new formula themselves.

`cross_above`/`cross_below` are the exception that proves the rule: two
functions inside the `signals` package that turned out to be genuinely
Tier 1 (an unambiguous boolean-crossing condition, thin wrappers over
`indicators.ts_ops.cross`) despite living in an otherwise Tier-2 module --
which is why they got a `manual` oracle in this pass while their
neighbors correctly did not.

## Reproducing this

```bash
pip install "TA-Lib" "empyrical-reloaded" statsmodels
pytest tests/differential/indicators tests/differential/evaluation \
       tests/differential/factors tests/differential/risk \
       tests/differential/timeseries tests/differential/portfolio \
       tests/differential/accounting tests/differential/execution \
       tests/differential/market_rules tests/differential/backtest \
       tests/differential/signals -v
```

Every test above is written to skip (not fail) when its oracle library
isn't installed, matching this repo's existing differential-test
convention (`tests/differential/_oracles.py`).
