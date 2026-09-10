# Contributing to quant-core

Thanks for considering a contribution. This project has a narrower scope than
most quant libraries on purpose (see [AGENTS.md](AGENTS.md) and
[docs/architecture.md](docs/architecture.md)); reading that first will save
you a rewritten PR.

## Before you write code

1. **Read the hard boundaries in [AGENTS.md](AGENTS.md).** No I/O, no hidden
   state, no business rules, no runtime framework. A PR that adds a
   `Manager`/`Engine`/`Service`, reads an environment variable, calls the
   network, or holds mutable module state will not be merged regardless of
   how well-tested it is.
2. **If you're adding a new public function**, check
   [docs/decisions/0006-admission-tiers.md](docs/decisions/0006-admission-tiers.md)
   first: deterministic (Tier 1) computations need an independent
   correctness oracle (a textbook formula, a paper, or a mature library);
   semantic (Tier 2) computations additionally need two real, independent
   downstream consumers per
   [ADR-0004](docs/decisions/0004-consumer-driven-admission.md). "I think
   this would be useful" is not, by itself, an admission criterion here.
3. **If you're changing an existing function's output for any input**, that
   is a numerical-semantics change under
   [docs/versioning.md](docs/versioning.md) regardless of whether you think
   of it as a bug fix. It requires a major-version-scoped CHANGELOG entry
   answering all four of: what changed, why, who is affected, and what a
   caller who needs the old behavior should do.

## Development setup

```bash
git clone https://github.com/yuping322/quant-core
cd quant-core
python -m pip install -e ".[dev]"
```

Optional extras: `.[solver]` (cvxpy, for `mean_variance_weights` /
`minimum_variance_weights`), `.[oracle]` (scipy/statsmodels/etc., only needed
to run `tests/differential` against real oracle implementations), `.[docs]`
(mkdocs, for building the documentation site locally).

## Before opening a PR

Run the same checks CI runs:

```bash
ruff check src tests scripts
ruff format --check src tests scripts   # `ruff format src tests scripts` to fix
mypy src/quant_core
pytest tests/unit tests/property tests/golden tests/integration -v
python scripts/check_docs.py
python scripts/check_catalog.py
python scripts/check_api_snapshot.py
```

If your change alters a public function's signature, regenerate the frozen
snapshot in the same commit:

```bash
python scripts/check_api_snapshot.py --update
```

If your change alters a public function's *numerical output*, regenerate the
affected golden anchor(s) in the same commit as your CHANGELOG entry (never
separately -- a golden-anchor diff with no CHANGELOG entry next to it is
treated as an accidental regression, not an intentional change):

```bash
QUANT_CORE_UPDATE_GOLDEN=1 pytest tests/golden -q
```

If you added a new public function, add a row to
[docs/migration/catalog.yaml](docs/migration/catalog.yaml) (`check_catalog.py`
enforces the catalog stays in sync with the actual public API) and at least
one golden anchor covering it.

## Tests we expect for a financial calculation

See [docs/quality.md](docs/quality.md) for the full list; in short, a new
numeric function should have:

- an example test on a hand-computable small sample;
- explicit NaN / empty / constant-input / insufficient-sample-size behavior;
- a test proving inputs are not mutated;
- a determinism test (same input -> same output);
- a golden anchor;
- a differential test against an independent implementation, where one is
  declared as this function's oracle.

## Commit and PR conventions

- Keep PRs scoped to one capability or one fix; large drive-by refactors
  make the golden-anchor and catalog diffs hard to review.
- Explain *why*, not just *what*, in the PR description when the change
  touches a convention decision (NaN handling, tie-breaking, rounding) --
  reviewers need to judge whether it belongs in `quant_core` at all, not
  just whether the code is correct.
- CI must be green (see the checks above) before review; a maintainer will
  not manually re-run a known-red check.

## Performance

`tests/benchmark/` has `pytest-benchmark` baselines for the known
`rolling(...).apply(..., raw=True)` / `panel.apply(..., axis=1)` hot spots
(see the module docstring there). Not run in CI -- timings are only
meaningful compared against a prior run on the same machine:

```bash
pytest tests/benchmark --benchmark-only -v
```

If you vectorize one of these, save a `--benchmark-json` before and after to
show the improvement in your PR description.

## Reporting a bug vs. proposing a new function

Use the issue templates under `.github/ISSUE_TEMPLATE/`. A bug report on an
existing function should include the exact input, the output you got, the
output you expected, and why (a formula, a paper, or another library's
result) -- "this doesn't look right" without a reference is hard to act on
for a library whose entire premise is numerical correctness.

## Security

Do not open a public issue for a suspected vulnerability -- see
[SECURITY.md](SECURITY.md).

## License

By contributing, you agree your contribution is licensed under this
project's [MIT License](LICENSE).
