# quant-core

English | [简体中文](README.zh-CN.md)

`quant-core` is a lightweight, stateless library of quantitative-computing
components.

It sits closer to NumPy, SciPy, statsmodels, or a well-built `utils` package
than to a research platform, a trading platform, or a business framework. The
core only provides reusable functions, immutable configuration objects, and
thin algorithm classes: callers pass in complete data and parameters, a
component returns a result, and nothing reads external state or owns business
process.

```python
result = function(data, parameters)
next_state = transition(previous_state, event, parameters)
```

## Quickstart

```python
import numpy as np
import pandas as pd

from quant_core.indicators.moving import ma
from quant_core.factors.cross_section import cross_zscore
from quant_core.evaluation.ic import cross_sectional_ic, ic_summary

rng = np.random.default_rng(0)
dates = pd.bdate_range("2024-01-02", periods=120)
symbols = [f"S{i:02d}" for i in range(20)]
prices = pd.DataFrame(
    100 * np.exp(np.cumsum(rng.normal(0, 0.01, size=(120, 20)), axis=0)),
    index=dates,
    columns=symbols,
)

# indicators -> factors -> evaluation, three independent modules composed
# by the caller -- quant_core never holds "the current pipeline" itself.
momentum = ma(prices, window=20) / prices - 1.0
factor = cross_zscore(momentum.dropna(how="all"))

forward_returns = prices.pct_change().shift(-1).reindex(factor.index)

ic = cross_sectional_ic(factor, forward_returns, method="rank", min_observations=5)
print(ic_summary(ic.dropna()))
```

```
pip install quant-core  # not yet published -- see "Project status" below
```

## Core principles

- No hidden state: no global singletons, current working directory, environment
  variables, or wall-clock time.
- No I/O: no data downloads, database connections, broker calls, or file
  management.
- No business rules: no strategy admission, approval, lifecycle, production
  configuration, or account policy.
- No business runtime framework: no event bus, scheduler, worker, run registry, or
  deployment service.
- Explicit computation: time, windows, fees, constraints, and missing-value
  handling are all passed in as parameters.
- Small components first: if a function solves the problem, no Engine,
  Manager, or Service gets created around it.
- Composable: a component's output is valid input to another component, but
  there is no central orchestrator.

## Components

| Module | Capability | Docs |
|---|---|---|
| `quant_core.timeseries` | In-memory time series alignment, point-in-time joins, adjustment, and panel transforms | [Time Series](docs/domains/01-timeseries.md) |
| `quant_core.indicators` | Rolling operators and technical indicators | [Indicators](docs/domains/02-indicators.md) |
| `quant_core.factors` | Factor construction, cross-sectional processing, and neutralization | [Factors](docs/domains/03-factors.md) |
| `quant_core.signals` | Direction, entry/exit, and target-strength calculations | [Signals](docs/domains/04-signals.md) |
| `quant_core.evaluation` | Factor, signal, and performance evaluation | [Evaluation](docs/domains/05-evaluation.md) |
| `quant_core.risk` | Covariance, exposure, risk contribution, and stress calculations | [Risk](docs/domains/06-risk.md) |
| `quant_core.portfolio` | Asset allocation, constraints, and portfolio optimization | [Portfolio](docs/domains/07-portfolio.md) |
| `quant_core.execution` | Rebalance deltas, fees, slippage, and reference fills | [Execution](docs/domains/08-execution.md) |
| `quant_core.accounting` | Cash, position, cost-basis, and P&L state transitions | [Accounting](docs/domains/09-accounting.md) |
| `quant_core.backtest` | Purely functional vectorized and event-sequence backtesting | [Backtest](docs/domains/10-backtest.md) |
| `quant_core.market_rules` | Price-limit, suspension, T+N, and lot-size tradability rules | [Market Rules](docs/domains/11-market-rules.md) |

`types` is not a domain module in its own right; shared types live in the
internal `_typing`/`_results` modules as needed. `features` was split into the
more precisely-named `indicators`, `factors`, and `signals`. Full rationale in
[Module naming and boundaries](docs/naming.md).

The table above is a map of domain candidates, not a committed API. Research
has already found that functions sharing the same name carry multiple
incompatible conventions across mainstream implementations and internal
projects; deterministic computations require an independent correctness
oracle, and semantic computations additionally require dual-consumer contract
evidence. See the
[domain implementation survey](docs/research/domain-implementation-survey.md)
and [ADR-0004](docs/decisions/0004-consumer-driven-admission.md).

**Stability note**: `signals`, `accounting`, `market_rules`, and `backtest`
were built as an explicit, documented exception to the two-real-consumer
admission bar described above (see
[docs/roadmap.md](docs/roadmap.md)). Their function-level tie-break, NaN, and
conflict-resolution conventions are recorded but not yet cross-checked against
a second independent real consumer -- treat them as more likely to gain a
documented, versioned convention change than the rest of the package. Every
public numeric function nonetheless has an explicit convention and a golden
anchor (see [Versioning and numerical semantics](docs/versioning.md)); nothing
here silently guesses.

## Out of scope

```text
Data sources and data publishing        -> external application or adapter
Strategy definition and research flow   -> downstream business project
Experiment/Run/Artifact tracking        -> external tool, e.g. MLflow
Task scheduling and event buses         -> external runtime
Admission, approval, and lifecycle      -> downstream business project
Broker and live-trading connections     -> external adapter/runtime

The small `quant_core.runtime` package is the one exception: it only performs
consumer-neutral admission receipt checks and invokes a consumer-owned adapter.
It does not load files, schedule work, or define ETF/SAA request and result
schemas. See [ADR-0007](docs/decisions/0007-thin-runtime-kernel.md).
CLI, API, UI, and reporting             -> external application
```

## Project status

`quant-core` is pre-1.0 (`0.1.0.dev0`) and not yet published to PyPI. Install
it straight from the repository in the meantime:

```bash
pip install "quant-core @ git+https://github.com/yuping322/quant-core"
```

The project's stability promise is about **contract stability**, not **code
immutability** -- see [Versioning and numerical semantics](docs/versioning.md)
for exactly what that means and how it is enforced (frozen golden numerical
anchors, a frozen public-signature snapshot, and a CHANGELOG discipline for
any change to output values). `1.0.0` itself is reserved for the point where
at least one capability has been adopted by two real downstream consumers per
[ADR-0004](docs/decisions/0004-consumer-driven-admission.md), each retiring
its own duplicate implementation.

## Documentation

Most prose documentation below is currently written in Chinese; the module
docstrings, code comments, and public API itself are in English throughout.

- [Design overview](docs/architecture.md)
- [Module naming and boundaries](docs/naming.md)
- [API design](docs/api-design.md)
- [Component index](docs/index.md)
- [Engineering quality](docs/quality.md)
- [Versioning and numerical semantics](docs/versioning.md)
- [Implementation roadmap](docs/roadmap.md)
- [Open-source project comparisons](docs/references.md)
- [Numerical comparison: quant-core vs. public libraries](docs/numerical-comparison.md)
- [Domain implementation survey: observe first, design the API second](docs/research/domain-implementation-survey.md)
- [Migration inventory: from legacy repositories to quant-core](docs/migration/inventory.md)
- [Migration technical plan](docs/migration/plan.md)
- [Detailed technical spec: package structure, signature conventions, and implementation](docs/migration/technical-spec.md)
- [CHANGELOG](CHANGELOG.md) / [full development log](docs/development-log.md)
- [Consumer-driven capability admission](docs/decisions/0004-consumer-driven-admission.md)
- [Exchange rules as an independent module](docs/decisions/0005-market-rules-module.md)
- [Admission tiers by source of correctness](docs/decisions/0006-admission-tiers.md)

Deterministic candidate implementations for `timeseries`, `indicators`,
`factors`, `evaluation`, `risk`, `portfolio`, and `execution` have been
migrated in; `signals`, `accounting`, `backtest`, and `market_rules` still need
per-function evaluation against the semantic admission rules. Full
per-function acceptance status is in the
[domain implementation survey and status check](docs/research/domain-implementation-survey.md).
None of this API is considered stable until it is closed out against golden
anchors, an independent oracle, and known numerical edge cases.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development workflow, and
[AGENTS.md](AGENTS.md) for the hard architectural boundaries every change must
respect (no I/O, no hidden state, no business rules -- see "Core principles"
above). [SECURITY.md](SECURITY.md) covers vulnerability reporting.

## License

[MIT](LICENSE).
