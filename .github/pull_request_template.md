<!--
Thanks for the PR. Please skim CONTRIBUTING.md if you haven't -- this
project has narrower admission criteria than most quant libraries.
-->

## What this changes

## Why

<!-- For a new public function: which admission tier (ADR-0006), and the
     oracle or two real consumers that justify it. For a fix to an existing
     function: is this a numerical-semantics change per docs/versioning.md? -->

## Checklist

- [ ] `ruff check src tests scripts` passes
- [ ] `ruff format --check src tests scripts` passes
- [ ] `mypy src/quant_core` passes
- [ ] `pytest tests/unit tests/property tests/golden tests/integration` passes
- [ ] `python scripts/check_docs.py` / `check_catalog.py` / `check_api_snapshot.py` pass
- [ ] New/changed public function has a golden anchor
      (`docs/migration/catalog.yaml` updated if new)
- [ ] If this changes any function's numerical output for any input: added a
      CHANGELOG.md entry answering what/why/who's-affected/what-to-do, in the
      same commit as the regenerated golden anchor(s)
- [ ] If this changes a public signature: `python scripts/check_api_snapshot.py --update` run in the same commit

## Numerical-semantics impact

<!-- "None" if this is purely internal/perf/typing with byte-identical
     output, per docs/versioning.md's three change categories. -->
