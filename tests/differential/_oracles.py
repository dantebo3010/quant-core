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
