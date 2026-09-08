from __future__ import annotations

from quant_core.backtest.folding import fold_events


def test_fold_events_hand_computed_sum():
    def add(state, event):
        new_state = state + event
        return new_state, new_state

    final_state, snapshots = fold_events(0, [1, 2, 3, 4], add)
    assert final_state == 10
    assert snapshots == [1, 3, 6, 10]


def test_fold_events_empty_events():
    final_state, snapshots = fold_events("initial", [], lambda s, e: (s, e))
    assert final_state == "initial"
    assert snapshots == []


def test_fold_events_snapshot_count_matches_event_count():
    events = list(range(10))
    _, snapshots = fold_events(0, events, lambda s, e: (s + e, s))
    assert len(snapshots) == len(events)


def test_fold_events_with_accounting_transition():
    from quant_core.accounting.ledger import apply_fill
    from quant_core.accounting.types import AccountState, Fill

    def transition(account, fill):
        new_account, entry = apply_fill(account, fill, fee=0.0)
        return new_account, entry.realized_pnl

    initial = AccountState(cash=1000.0, positions={})
    fills = [Fill("AAA", 100.0, 10.0), Fill("AAA", -50.0, 12.0)]
    final_state, pnls = fold_events(initial, fills, transition)
    assert final_state.positions["AAA"].quantity == 50.0
    assert pnls == [0.0, 50.0 * (12.0 - 10.0)]
