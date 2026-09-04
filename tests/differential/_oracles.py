"""Optional-dependency oracle access for differential tests.

Every oracle is imported lazily and skipped (not failed) when unavailable,
so `pytest tests/unit` never needs these packages. See
docs/migration/technical-spec.md section 4.4.
"""

from __future__ import annotations

import importlib
import os

import pytest


def require(module_name: str, extra_hint: str = "oracle"):
    """Import and return a module, or skip the test if it's unavailable."""
    try:
        return importlib.import_module(module_name)
    except ImportError:
        pytest.skip(f"{module_name} not installed; install the '{extra_hint}' extra to run this test")


def require_analysis_v2():
    """Return the analysis_v2 package root, located via ANALYSIS_V2_PATH.

    analysis_v2 is never a quant_core dependency (declared or otherwise); it
    is injected purely for differential testing during migration.
    """
    path = os.environ.get("ANALYSIS_V2_PATH")
    if not path:
        pytest.skip("ANALYSIS_V2_PATH not set; skipping differential test against analysis_v2")
    import sys

    if path not in sys.path:
        sys.path.insert(0, path)
    try:
        return importlib.import_module("analysis_v2")
    except ImportError:
        pytest.skip(f"could not import analysis_v2 from {path!r}")


def require_analysis_v2_module(relative_path: str):
    """Load a single analysis_v2 source file directly via its file path,
    bypassing ``analysis_v2/__init__.py`` and intermediate package
    ``__init__.py`` files entirely.

    Several analysis_v2 subpackages (e.g. ``factors/__init__.py``) pull in
    a long chain of production dependencies (pydantic, duckdb, ...) purely
    as import-time side effects, even though the specific module under
    test (e.g. ``factors/cross_section_ops.py``) has none of its own. Using
    ``importlib.import_module("analysis_v2.factors.cross_section_ops")``
    would drag in that whole chain just to reach one leaf file. Loading the
    file directly avoids it, and is the only way several oracle modules in
    this migration are reachable without installing analysis_v2's full
    production dependency set.

    Parameters
    ----------
    relative_path : str
        Path relative to the analysis_v2 repository root, e.g.
        ``"analysis_v2/factors/cross_section_ops.py"``.
    """
    path = os.environ.get("ANALYSIS_V2_PATH")
    if not path:
        pytest.skip("ANALYSIS_V2_PATH not set; skipping differential test against analysis_v2")
    import importlib.util
    from pathlib import Path

    file_path = Path(path) / relative_path
    if not file_path.exists():
        pytest.skip(f"oracle file not found: {file_path}")

    import sys as _sys

    if path not in _sys.path:
        _sys.path.insert(0, path)

    module_name = f"_oracle_{file_path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        pytest.skip(f"could not load oracle module from {file_path}")
    module = importlib.util.module_from_spec(spec)
    # Register in sys.modules before exec: some source files use dataclasses
    # with string type annotations, which the dataclasses module resolves
    # via sys.modules[cls.__module__] -- without this the lookup raises
    # AttributeError on None instead of a clean ImportError/skip.
    _sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except ImportError as exc:
        pytest.skip(f"oracle module {file_path} has unmet dependencies: {exc}")
    finally:
        _sys.modules.pop(module_name, None)
    return module


def require_analysis_v2_dotted(dotted_path: str):
    """Load an analysis_v2 module by its real dotted path (e.g.
    "analysis_v2.factors.expression.functions") via normal package import.

    Use this instead of require_analysis_v2_module when the target file
    itself uses relative imports (``from ...indicators import x``), which
    only resolve under real package context -- direct file loading via
    spec_from_file_location breaks those. The cost is pulling in whatever
    dependency chain the parent packages' __init__.py files carry; if
    that chain is unmet in this environment, skip (not fail) says so.
    """
    path = os.environ.get("ANALYSIS_V2_PATH")
    if not path:
        pytest.skip("ANALYSIS_V2_PATH not set; skipping differential test against analysis_v2")
    import sys as _sys

    if path not in _sys.path:
        _sys.path.insert(0, path)
    import importlib

    try:
        return importlib.import_module(dotted_path)
    except ImportError as exc:
        pytest.skip(f"oracle module {dotted_path} has unmet dependencies: {exc}")
