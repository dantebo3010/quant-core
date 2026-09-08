"""Keeps docs/migration/catalog.yaml honest against the real API surface.

Three checks, escalating in what they need to actually run:

  A. Every public function in ``quant_core`` has exactly one catalog entry,
     and the catalog has no entry for a function that no longer exists.
     Always runs; needs nothing but this checkout. This is the check that
     stops the catalog from drifting the way docs/roadmap.md and
     docs/migration/inventory.md already have (docs/migration/plan.md
     section 5, batch B15).

  B. Every catalog entry's ``source`` paths exist in the origin repo. Only
     runs for a source repo whose checkout path is given via an environment
     variable (see ``SOURCE_REPO_ENV`` below); otherwise that repo's entries
     are skipped, not silently passed -- the skip is reported by name so a
     CI job that meant to check this can fail loudly if it forgot to set
     the variable (``--require source``).

  C. Every catalog entry's ``consumers`` list is real: each named consumer
     repo actually imports that function from ``quant_core`` rather than a
     local copy. Only runs for a consumer repo whose checkout path is given
     via an environment variable (see ``CONSUMER_REPO_ENV``); same
     skip-and-report behaviour as B (``--require consumers``).

Usage:
    python scripts/check_catalog.py                       # check A only, always
    ANALYSIS_V2_PATH=... python scripts/check_catalog.py   # A + B for analysis_v2
    python scripts/check_catalog.py --require source consumers   # fail (not skip)
                                                                  # if B/C can't run
"""

from __future__ import annotations

import argparse
import ast
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "quant_core"
CATALOG_PATH = ROOT / "docs" / "migration" / "catalog.yaml"

# repo name (as it appears in a catalog entry's `source`/`consumers` list,
# e.g. "analysis_v2/...", consumers: ["short-alpha-admission"]) -> the env
# var pointing at a local checkout of it. Extend this as B16+ batches and
# adoptions add more source/consumer repos.
SOURCE_REPO_ENV = {
    "analysis_v2": "ANALYSIS_V2_PATH",
    "factor-portfolio-engine": "FACTOR_PORTFOLIO_ENGINE_PATH",
}
CONSUMER_REPO_ENV = {
    "short-alpha-admission": "SHORT_ALPHA_ADMISSION_PATH",
    "factor-portfolio-engine": "FACTOR_PORTFOLIO_ENGINE_PATH",
    "investment-platform": "INVESTMENT_PLATFORM_PATH",
    "analysis_v2": "ANALYSIS_V2_PATH",
}


def public_api() -> set[str]:
    """Every public (non-underscore) top-level function in quant_core."""
    names: set[str] = set()
    for path in SRC.rglob("*.py"):
        if path.name.startswith("_") or path.name == "__init__.py":
            continue
        dotted = ".".join(path.relative_to(ROOT / "src").with_suffix("").parts)
        tree = ast.parse(path.read_text())
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
                names.add(f"{dotted}.{node.name}")
    return names


def load_catalog() -> list[dict]:
    if not CATALOG_PATH.exists():
        print(f"FAIL: {CATALOG_PATH} does not exist", file=sys.stderr)
        raise SystemExit(1)
    with CATALOG_PATH.open() as f:
        entries = yaml.safe_load(f) or []
    if not isinstance(entries, list):
        print("FAIL: catalog.yaml must be a list of entries", file=sys.stderr)
        raise SystemExit(1)
    return entries


def check_a(entries: list[dict]) -> list[str]:
    errors = []
    code_api = public_api()
    catalog_api = [e["api"] for e in entries]

    seen: set[str] = set()
    for api in catalog_api:
        if api in seen:
            errors.append(f"duplicate catalog entry: {api}")
        seen.add(api)

    missing_from_catalog = code_api - set(catalog_api)
    for api in sorted(missing_from_catalog):
        errors.append(f"public function has no catalog entry: {api}")

    stale_in_catalog = set(catalog_api) - code_api
    for api in sorted(stale_in_catalog):
        errors.append(f"catalog entry has no matching function (renamed/removed?): {api}")

    return errors


def repo_prefix(path: str) -> str:
    """First path segment, e.g. 'analysis_v2/foo/bar.py' -> 'analysis_v2'."""
    return path.split("/", 1)[0]


def check_b(entries: list[dict], require: bool) -> list[str]:
    errors: list[str] = []
    checked_repos: set[str] = set()
    skipped_repos: set[str] = set()

    for e in entries:
        for src in e.get("source", []):
            file_part = src.split("::", 1)[0]  # strip an optional ::symbol suffix
            repo = repo_prefix(file_part)
            env_var = SOURCE_REPO_ENV.get(repo)
            if env_var is None:
                continue  # unknown repo prefix; nothing we can check it against
            repo_root = os.environ.get(env_var)
            if not repo_root:
                skipped_repos.add(repo)
                continue
            checked_repos.add(repo)
            # file_part already includes the repo name as its first segment
            # (e.g. "analysis_v2/analysis_v2/backtesting/metrics.py"); the
            # env var points at the outer checkout root.
            candidate = Path(repo_root) / Path(*Path(file_part).parts[1:])
            if not candidate.exists():
                errors.append(f"{e['api']}: source file not found: {candidate}")

    for repo in sorted(skipped_repos - checked_repos):
        msg = f"check B skipped for repo '{repo}': {SOURCE_REPO_ENV[repo]} not set"
        if require:
            errors.append(msg)
        else:
            print(f"SKIP: {msg}")

    return errors


def consumer_actually_imports(repo_root: str, api: str) -> bool:
    module, _, fn = api.rpartition(".")
    needles = (f"from {module} import", f"import {module}", f"{module}.{fn}")
    for path in Path(repo_root).rglob("*.py"):
        if "/.git/" in str(path):
            continue
        try:
            text = path.read_text(errors="ignore")
        except OSError:
            continue
        if any(n in text for n in needles):
            return True
    return False


def check_c(entries: list[dict], require: bool) -> list[str]:
    errors: list[str] = []
    checked_repos: set[str] = set()
    skipped_repos: set[str] = set()

    for e in entries:
        for consumer in e.get("consumers", []):
            env_var = CONSUMER_REPO_ENV.get(consumer)
            if env_var is None:
                errors.append(f"{e['api']}: consumer '{consumer}' has no entry in CONSUMER_REPO_ENV")
                continue
            repo_root = os.environ.get(env_var)
            if not repo_root:
                skipped_repos.add(consumer)
                continue
            checked_repos.add(consumer)
            if not consumer_actually_imports(repo_root, e["api"]):
                errors.append(
                    f"{e['api']}: catalog claims '{consumer}' consumes this, "
                    f"but no import of it was found under {repo_root}"
                )

    for repo in sorted(skipped_repos - checked_repos):
        msg = f"check C skipped for repo '{repo}': {CONSUMER_REPO_ENV[repo]} not set"
        if require:
            errors.append(msg)
        else:
            print(f"SKIP: {msg}")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--require",
        nargs="*",
        choices=["source", "consumers"],
        default=[],
        help="treat a skipped check B ('source') or C ('consumers') as a failure "
        "instead of a skip -- use this in a CI job that is supposed to have the "
        "relevant repo(s) checked out.",
    )
    args = parser.parse_args()

    entries = load_catalog()
    errors = check_a(entries)
    errors += check_b(entries, require="source" in args.require)
    errors += check_c(entries, require="consumers" in args.require)

    if errors:
        print(f"\ncatalog check FAILED ({len(errors)} problem(s)):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(f"catalog check OK: {len(entries)} entries, {len(public_api())} public functions in sync")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
