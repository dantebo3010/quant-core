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
        pytest.skip(
            f"{module_name} not installed; install the '{extra_hint}' extra to run this test"
        )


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


def require_module_from_env(env_var: str, relative_path: str):
    """Load a single source file directly via its file path from a repo
    checkout named by ``env_var``, bypassing that repo's own package
    ``__init__.py`` files entirely.

    Several source repos' subpackages (e.g. analysis_v2's
    ``factors/__init__.py``) pull in a long chain of production
    dependencies (pydantic, duckdb, ...) purely as import-time side
    effects, even though the specific module under test (e.g.
    ``factors/cross_section_ops.py``) has none of its own. Using
    ``importlib.import_module(...)`` on the dotted path would drag in that
    whole chain just to reach one leaf file. Loading the file directly
    avoids it, and is the only way several oracle modules in this
    migration are reachable without installing the source repo's full
    production dependency set.

    Some target files use *relative* imports within their own package
    (e.g. analysis_v2's ``backtesting/metrics.py`` has
    ``from ..backtesting.types import ...``). A relative import needs
    ``__package__`` to resolve, which in turn needs the ancestor packages
    to already be present in ``sys.modules``. This function registers bare
    stub package objects for those ancestors -- with a real ``__path__``
    so that any submodule they resolve to still loads for real from disk
    -- without ever executing the ancestors' actual ``__init__.py``, which
    is where the heavy dependency chain lives. The stubs are removed again
    once this function returns, so they cannot leak into a later call that
    needs the real package.

    Parameters
    ----------
    env_var : str
        Environment variable naming a local checkout of the source repo,
        e.g. ``"ANALYSIS_V2_PATH"`` or ``"FACTOR_PORTFOLIO_ENGINE_PATH"``.
    relative_path : str
        Path relative to that repo's root, e.g.
        ``"analysis_v2/factors/cross_section_ops.py"`` or
        ``"src/fpe/packs/stock_target_v1/solver.py"``.
    """
    path = os.environ.get(env_var)
    if not path:
        pytest.skip(f"{env_var} not set; skipping differential test against {relative_path}")
    import importlib.util
    import sys as _sys
    import types as _types
    from pathlib import Path

    root = Path(path)
    file_path = root / relative_path
    if not file_path.exists():
        pytest.skip(f"oracle file not found: {file_path}")

    if path not in _sys.path:
        _sys.path.insert(0, path)

    package_parts = list(Path(relative_path).parts[:-1])
    added_stub_names: list[str] = []
    dotted: list[str] = []
    for part in package_parts:
        dotted.append(part)
        pkg_name = ".".join(dotted)
        if pkg_name in _sys.modules:
            continue
        stub = _types.ModuleType(pkg_name)
        stub.__path__ = [str(root.joinpath(*dotted))]
        _sys.modules[pkg_name] = stub
        added_stub_names.append(pkg_name)

    module_name = ".".join([*package_parts, file_path.stem]) if package_parts else file_path.stem
    try:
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
    finally:
        for pkg_name in added_stub_names:
            _sys.modules.pop(pkg_name, None)


def require_analysis_v2_module(relative_path: str):
    """``require_module_from_env("ANALYSIS_V2_PATH", relative_path)``.

    ``relative_path`` is relative to the analysis_v2 repository root, e.g.
    ``"analysis_v2/factors/cross_section_ops.py"``. See
    :func:`require_module_from_env` for why this loads the file directly
    rather than importing the dotted module path.
    """
    return require_module_from_env("ANALYSIS_V2_PATH", relative_path)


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


def require_analysis_v2_mock_data_source():
    """Instantiate analysis_v2's ``MockDataSource`` and install it as the
    active data source on its ``DataSourceContext``, for end-to-end tests
    that drive a *real* ``FactorBase`` subclass through its actual
    ``compute()``/``compute_batch()`` path (see
    tests/differential/end_to_end/) rather than comparing against
    analysis_v2's underlying pure-function modules directly.

    ``MockDataSource`` is deterministic per symbol (same symbol -> same
    generated OHLCV every call, verified empirically: fetching a larger
    ``count`` and taking the tail reproduces a smaller fetch's values
    exactly), so tests using this need no other fixture for reproducibility.

    Returns the ``MockDataSource`` instance itself, so a test can also call
    ``ds.get_stock_daily(...)`` directly to build the same underlying panel
    a factor's ``compute()`` used, and feed it to the quant_core function
    under test.
    """
    ctx_mod = require_analysis_v2_dotted("analysis_v2.data.context")
    mock_mod = require_analysis_v2_dotted("analysis_v2.data.mock_adapter")
    ds = mock_mod.MockDataSource()
    ctx_mod.DataSourceContext.set_data_source(ds)
    return ds
