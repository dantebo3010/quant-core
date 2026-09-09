"""Freezes quant_core's public *signature* surface in docs/api-snapshot.txt.

docs/versioning.md's promises are about numbers (golden anchors) and about
semantics (CHANGELOG entries). Neither notices a *signature* change: a
parameter renamed, a default flipped, a keyword-only marker moved, or a
name quietly dropped from a package's ``__all__`` all pass every existing
check while breaking callers -- and quant_core's whole reason to exist is
that business repositories call it instead of copying it.

This snapshot closes that gap. It records, for every public function
(same definition as ``scripts/check_catalog.py::public_api``):

    quant_core.indicators.moving.ma(series: pd.Series, *, window: int) -> pd.Series

and, for every package, the exported name list:

    quant_core.indicators.__all__: adx, atr, ...

Signatures are read from the AST, so this script needs no third-party
imports and cannot be fooled by a decorator that rewrites ``__signature__``.

Usage:
    python scripts/check_api_snapshot.py            # fail on any drift
    python scripts/check_api_snapshot.py --update   # rewrite the snapshot
"""

from __future__ import annotations

import argparse
import ast
import difflib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "quant_core"
SNAPSHOT_PATH = ROOT / "docs" / "api-snapshot.txt"

HEADER = """# Public signature surface of quant_core, frozen.
#
# Regenerate with `python scripts/check_api_snapshot.py --update`. Any diff
# here is an API change: record it in CHANGELOG.md under the version whose
# compatibility it affects (docs/versioning.md sections 2 and 6) in the same
# commit that updates this file. A renamed parameter or a changed default is
# a breaking change for keyword callers even when the numbers do not move.
"""


def _signature_lines() -> list[str]:
    lines: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        dotted = ".".join(path.relative_to(ROOT / "src").with_suffix("").parts)
        tree = ast.parse(path.read_text())

        if path.name == "__init__.py":
            package = dotted.removesuffix(".__init__")
            for node in tree.body:
                if not isinstance(node, ast.Assign):
                    continue
                targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
                if "__all__" not in targets or not isinstance(node.value, ast.List):
                    continue
                names = [
                    element.value
                    for element in node.value.elts
                    if isinstance(element, ast.Constant)
                ]
                lines.append(f"{package}.__all__: {', '.join(names)}")
            continue

        if path.name.startswith("_"):
            continue
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if node.name.startswith("_"):
                continue
            returns = f" -> {ast.unparse(node.returns)}" if node.returns else ""
            lines.append(f"{dotted}.{node.name}({ast.unparse(node.args)}){returns}")
    return sorted(lines)


def render() -> str:
    return HEADER + "\n" + "\n".join(_signature_lines()) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update", action="store_true", help="rewrite the snapshot file")
    args = parser.parse_args()

    current = render()
    if args.update:
        SNAPSHOT_PATH.write_text(current)
        print(f"wrote {SNAPSHOT_PATH.relative_to(ROOT)}")
        return 0

    if not SNAPSHOT_PATH.exists():
        print(
            f"FAIL: {SNAPSHOT_PATH} does not exist; create it with --update",
            file=sys.stderr,
        )
        return 1

    recorded = SNAPSHOT_PATH.read_text()
    if recorded == current:
        n = len([line for line in current.splitlines() if line and not line.startswith("#")])
        print(f"api snapshot OK: {n} frozen signatures/exports")
        return 0

    diff = difflib.unified_diff(
        recorded.splitlines(keepends=True),
        current.splitlines(keepends=True),
        fromfile="docs/api-snapshot.txt (recorded)",
        tofile="quant_core (current)",
    )
    print("api snapshot FAILED: the public signature surface changed:\n", file=sys.stderr)
    sys.stderr.writelines(diff)
    print(
        "\nIf the change is intended, run `python scripts/check_api_snapshot.py --update` "
        "and record it in CHANGELOG.md in the same commit.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
