"""Settlement-date and sellable-quantity calendar arithmetic (T+N).

``sessions`` here is a sorted, deduplicated calendar of valid trading days
(e.g. a full year's A-share trading calendar) -- the caller's
responsibility per ADR-0005 ("规则参数缺失时抛出异常，而不是回退到某个
市场的隐含默认值"): this module never invents a trading calendar, and
``trade_date`` must itself be a session in that calendar (raises
otherwise, rather than silently rounding to the nearest one).
"""

from __future__ import annotations

import numpy as np

from quant_core._validate import require_finite


def _validate_settlement_days(settlement_days: int) -> int:
    if isinstance(settlement_days, bool) or not isinstance(
        settlement_days, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"settlement_days must be an integer, got {type(settlement_days).__name__}")
    if (
        not np.isfinite(settlement_days)
        or settlement_days < 0
        or settlement_days != int(settlement_days)
    ):
        raise ValueError(f"settlement_days must be a non-negative integer, got {settlement_days!r}")
    return int(settlement_days)


def settlement_date(trade_date, *, settlement_days: int, sessions: np.ndarray):
    """The trading session ``settlement_days`` sessions after ``trade_date``
    (T+N: ``settlement_days=1`` is the very next session).

    ``trade_date`` may be scalar or array-like; the return matches that
    shape. ``sessions`` must be sorted ascending with no duplicates.
    ``settlement_days`` must be a non-negative integer -- a negative value
    would mean "settles before the trade happened", which is not T+N
    settlement, just an unvalidated arithmetic accident.

    Raises
    ------
    ValueError
        If ``settlement_days`` is negative or not integral, or if any
        ``trade_date`` is not itself present in ``sessions``. A settlement
        beyond the known calendar returns ``None`` (scalar) or ``None`` in
        the corresponding array slot: the absence of a future session is a
        normal end-of-calendar condition, not malformed input.
    """
    settlement_days = _validate_settlement_days(settlement_days)
    sessions_arr = np.asarray(sessions)
    if sessions_arr.ndim != 1 or len(sessions_arr) == 0:
        raise ValueError("sessions must be a non-empty one-dimensional calendar")
    if len(np.unique(sessions_arr)) != len(sessions_arr) or np.any(
        sessions_arr[1:] < sessions_arr[:-1]
    ):
        raise ValueError("sessions must be sorted ascending with no duplicates")
    is_scalar = np.ndim(trade_date) == 0
    trade_date_arr = np.atleast_1d(np.asarray(trade_date))

    idx = np.searchsorted(sessions_arr, trade_date_arr)
    out_of_range = idx >= len(sessions_arr)
    if out_of_range.any():
        raise ValueError(f"trade_date {trade_date_arr[out_of_range]} is not in `sessions`")
    mismatched = sessions_arr[idx] != trade_date_arr
    if mismatched.any():
        raise ValueError(f"trade_date {trade_date_arr[mismatched]} is not a session in `sessions`")

    target_idx = idx + settlement_days
    out_of_range = target_idx >= len(sessions_arr)
    if out_of_range.any():
        # Preserve the calendar dtype whenever every result is known. If a
        # tail result is unknown, object dtype lets us represent it explicitly
        # as None without inventing a sentinel that could collide with a real
        # session label.
        result = np.empty(len(target_idx), dtype=object)
        known = ~out_of_range
        result[known] = sessions_arr[target_idx[known]]
        result[out_of_range] = None
    else:
        result = sessions_arr[target_idx]
    return result[0] if is_scalar else result


def sellable_quantity(lots, *, as_of, settlement_days: int, sessions: np.ndarray) -> float:
    """Total quantity across ``lots`` whose T+N settlement date has
    occurred at or before ``as_of``.

    ``lots`` is a sequence of ``(trade_date, quantity)`` pairs -- the
    caller decides how batches are formed (FIFO, per-fill, etc., per
    docs/domains/11-market-rules.md: "调用方决定批次的先进先出或其他配对
    规则"), this function only sums whichever batches have settled.
    """
    lots = list(lots)
    if not lots:
        return 0.0
    settlement_days = _validate_settlement_days(settlement_days)
    trade_dates = np.array([trade_date for trade_date, _ in lots])
    quantities = np.array([quantity for _, quantity in lots], dtype=float)
    require_finite(quantities, name="sellable_quantity: lot quantities")
    # Validate that every trade date is a real session, but do not ask
    # settlement_date() to walk beyond the supplied calendar. A lot traded
    # on the last known session simply has not settled yet as of that point;
    # it must contribute zero rather than aborting the whole account query.
    settlement_date(trade_dates, settlement_days=0, sessions=sessions)
    sessions_arr = np.asarray(sessions)
    indices = np.searchsorted(sessions_arr, trade_dates)
    target_indices = indices + settlement_days
    settled = target_indices < len(sessions_arr)
    safe_indices = np.minimum(target_indices, len(sessions_arr) - 1)
    settle_dates = sessions_arr[safe_indices]
    settled &= settle_dates <= as_of
    return float(quantities[settled].sum())
