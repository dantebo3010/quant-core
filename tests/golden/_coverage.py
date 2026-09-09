"""Automatic golden-coverage recording.

docs/versioning.md section 5 promises "每个公共数值函数至少一个锚点". Until
now that promise had no machine-checkable evidence: anchor names
(``indicators.ma``, ``evaluation.ann_ret_geo``, ...) are free-form strings
that do not mechanically correspond to function names, so nothing could
tell whether ~100 anchors covered 100 of the 222 public functions or 30 of
them.

This module derives that mapping instead of asking anyone to maintain it.
While a golden test runs, a profiler records two kinds of event in order:

    call:<api>      a public quant_core function was called *directly from
                    the test body* (not from inside another quant_core
                    function -- an internal helper call is not evidence
                    that the helper's own output is frozen)
    anchor:<name>   assert_golden froze a value under that anchor

Each run of consecutive ``call`` events is attributed to the run of
``anchor`` events that immediately follows it: those are the anchors whose
frozen values those calls fed into. One call followed by three anchors is
a multi-output function (``macd`` freezing dif/dea/hist); three calls
followed by one anchor is several results frozen together. A call with no
anchor after it in that test produced nothing frozen and is therefore
*not* counted as covered.

Set ``QUANT_CORE_GOLDEN_COVERAGE=<path>`` to write the resulting
``{api: [anchor, ...]}`` map as JSON; ``scripts/check_golden_coverage.py``
turns it into a CI gate.
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src" / "quant_core"
_GOLDEN_DIR = Path(__file__).resolve().parent

_events: list[tuple[str, str]] = []
_map: defaultdict[str, set[str]] = defaultdict(set)
_enabled = False


def _api_name(code) -> str | None:
    """Fully-qualified name if ``code`` is a public top-level quant_core
    function, else ``None``.

    Mirrors ``scripts/check_catalog.py::public_api``'s definition of the
    public surface: a non-underscore function defined at module level in a
    non-underscore module. Nested functions and methods are excluded by
    the ``co_qualname == co_name`` test, so e.g. a closure defined inside a
    public function never counts as its own API.
    """
    path = Path(code.co_filename)
    try:
        relative = path.relative_to(_SRC)
    except ValueError:
        return None
    if path.name.startswith("_") or path.name == "__init__.py":
        return None
    if code.co_name.startswith("_") or code.co_qualname != code.co_name:
        return None
    dotted = ".".join(("quant_core", *relative.with_suffix("").parts))
    return f"{dotted}.{code.co_name}"


def _profile(frame, event, _arg):
    if event != "call":
        return
    api = _api_name(frame.f_code)
    if api is None:
        return
    caller = frame.f_back
    # Only a call made from the test body itself is evidence that *this*
    # function's own output is what the following anchor freezes.
    if caller is None or not str(Path(caller.f_code.co_filename)).startswith(str(_GOLDEN_DIR)):
        return
    _events.append(("call", api))


def record_anchor(name: str) -> None:
    """Called by :func:`tests.golden._harness.assert_golden`."""
    if _enabled:
        _events.append(("anchor", name))


def start_test() -> None:
    _events.clear()


def end_test() -> None:
    """Attribute each run of calls to the run of anchors that follows it."""
    pending: list[str] = []
    after_anchor = False
    for kind, value in _events:
        if kind == "call":
            if after_anchor:
                pending = []
                after_anchor = False
            pending.append(value)
        else:
            for api in pending:
                _map[api].add(value)
            after_anchor = True
    _events.clear()


def enable() -> bool:
    """Turn recording on if ``QUANT_CORE_GOLDEN_COVERAGE`` is set."""
    global _enabled
    _enabled = bool(os.environ.get("QUANT_CORE_GOLDEN_COVERAGE"))
    if _enabled:
        sys.setprofile(_profile)
    return _enabled


def write() -> None:
    out = os.environ.get("QUANT_CORE_GOLDEN_COVERAGE")
    if not out:
        return
    sys.setprofile(None)
    Path(out).write_text(
        json.dumps({api: sorted(anchors) for api, anchors in sorted(_map.items())}, indent=2)
    )
