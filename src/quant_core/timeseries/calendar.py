"""Trading-session calendar arithmetic: shifting a date by N trading
sessions against a caller-supplied calendar.

``sessions`` is always a caller-supplied sorted array of valid trading
days -- this module never invents or bundles a trading calendar for any
market (same rule as :mod:`quant_core.market_rules.settlement`, which
this generalizes: settlement is "shift by N sessions", nothing more).
"""

from __future__ import annotations

import numpy as np


def shift_sessions(dates, *, periods: int, sessions: np.ndarray):
    """Shift each of ``dates`` by ``periods`` trading sessions against
    ``sessions`` (positive = forward, negative = backward, ``0`` =
    identity). ``dates`` may be scalar or array-like; the return matches
    that shape.

    Raises
    ------
    ValueError
        If any date is not itself present in ``sessions``, or if shifting
        by ``periods`` runs outside the range of ``sessions``.
    """
    sessions_arr = np.asarray(sessions)
    is_scalar = np.ndim(dates) == 0
    dates_arr = np.atleast_1d(np.asarray(dates))

    idx = np.searchsorted(sessions_arr, dates_arr)
    out_of_range = (idx >= len(sessions_arr)) | (idx < 0)
    if out_of_range.any():
        raise ValueError(f"date {dates_arr[out_of_range]} is not in `sessions`")
    mismatched = sessions_arr[idx] != dates_arr
    if mismatched.any():
        raise ValueError(f"date {dates_arr[mismatched]} is not a session in `sessions`")

    target_idx = idx + periods
    if (target_idx < 0).any() or (target_idx >= len(sessions_arr)).any():
        raise ValueError(f"shifting by periods={periods} runs outside the given `sessions` range")
    result = sessions_arr[target_idx]
    return result[0] if is_scalar else result
