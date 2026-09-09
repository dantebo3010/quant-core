"""Wires tests/golden/_coverage.py's recorder into the golden test run.

Inactive (zero profiler overhead, nothing written) unless
``QUANT_CORE_GOLDEN_COVERAGE`` names an output path -- see that module's
docstring and scripts/check_golden_coverage.py.
"""

from __future__ import annotations

import pytest

from tests.golden import _coverage


def pytest_configure(config):
    _coverage.enable()


def pytest_unconfigure(config):
    _coverage.write()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    _coverage.start_test()
    yield
    _coverage.end_test()
