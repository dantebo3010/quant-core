from __future__ import annotations

import numpy as np
import pytest

from quant_core.timeseries.calendar import shift_sessions

SESSIONS = np.array(
    ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09"],
    dtype="datetime64[D]",
)


def test_shift_sessions_forward():
    result = shift_sessions(np.datetime64("2024-01-02"), periods=2, sessions=SESSIONS)
    assert result == np.datetime64("2024-01-04")


def test_shift_sessions_backward():
    result = shift_sessions(np.datetime64("2024-01-08"), periods=-1, sessions=SESSIONS)
    assert result == np.datetime64("2024-01-05")


def test_shift_sessions_zero_is_identity():
    result = shift_sessions(np.datetime64("2024-01-04"), periods=0, sessions=SESSIONS)
    assert result == np.datetime64("2024-01-04")


def test_shift_sessions_array_input():
    dates = np.array(["2024-01-02", "2024-01-03"], dtype="datetime64[D]")
    result = shift_sessions(dates, periods=1, sessions=SESSIONS)
    np.testing.assert_array_equal(
        result, np.array(["2024-01-03", "2024-01-04"], dtype="datetime64[D]")
    )


def test_shift_sessions_rejects_non_session_date():
    with pytest.raises(ValueError):
        shift_sessions(np.datetime64("2024-01-06"), periods=1, sessions=SESSIONS)


def test_shift_sessions_rejects_out_of_range():
    with pytest.raises(ValueError):
        shift_sessions(np.datetime64("2024-01-02"), periods=-1, sessions=SESSIONS)
    with pytest.raises(ValueError):
        shift_sessions(np.datetime64("2024-01-09"), periods=1, sessions=SESSIONS)
