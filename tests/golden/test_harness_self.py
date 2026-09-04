"""Self-test for the golden harness: not a domain test, verifies the
mechanism itself works before any real function depends on it.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from tests.golden._harness import assert_golden


def test_golden_roundtrip_series(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANT_CORE_UPDATE_GOLDEN", "1")
    import tests.golden._harness as h

    monkeypatch.setattr(h, "_DATA_DIR", tmp_path)
    s = pd.Series([1.0, np.nan, 3.0], index=["a", "b", "c"])
    h.assert_golden("meta.roundtrip", {"x": 1}, s, rtol=0, atol=0)

    monkeypatch.delenv("QUANT_CORE_UPDATE_GOLDEN")
    h.assert_golden("meta.roundtrip", {"x": 1}, s, rtol=0, atol=0)


def test_golden_digest_changes_on_input_change(tmp_path, monkeypatch):
    import tests.golden._harness as h

    monkeypatch.setattr(h, "_DATA_DIR", tmp_path)
    monkeypatch.setenv("QUANT_CORE_UPDATE_GOLDEN", "1")
    h.assert_golden("meta.digest", {"x": 1}, 42.0, rtol=0, atol=0)

    monkeypatch.delenv("QUANT_CORE_UPDATE_GOLDEN")
    try:
        h.assert_golden("meta.digest", {"x": 2}, 42.0, rtol=0, atol=0)
        raise AssertionError("expected digest mismatch to raise")
    except AssertionError as e:
        assert "digest" in str(e)


def test_golden_missing_file_fails_without_update_flag(tmp_path, monkeypatch):
    import tests.golden._harness as h

    monkeypatch.setattr(h, "_DATA_DIR", tmp_path)
    monkeypatch.delenv("QUANT_CORE_UPDATE_GOLDEN", raising=False)
    try:
        h.assert_golden("meta.missing", {}, 1.0, rtol=0, atol=0)
        raise AssertionError("expected missing golden to raise")
    except AssertionError as e:
        assert "no golden file" in str(e)
