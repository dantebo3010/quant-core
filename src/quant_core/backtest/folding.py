"""Explicit event folding: apply a caller-supplied transition function to
a sequence of events, threading state through, collecting a snapshot per
event.

This is a generic left-fold (``functools.reduce`` with a snapshot
collected at each step) -- it has no financial semantics of its own.
Pairing it with :mod:`quant_core.accounting`'s ``apply_fill``/etc. as the
``transition`` gives an event-driven reference backtest, but
``fold_events`` itself does not know that -- callers wire it to whatever
domain transition they need (docs/domains/10-backtest.md's "薄组合层").
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import TypeVar

State = TypeVar("State")
Event = TypeVar("Event")
Snapshot = TypeVar("Snapshot")


def fold_events(
    initial_state: State,
    events: Iterable[Event],
    transition: Callable[[State, Event], tuple[State, Snapshot]],
) -> tuple[State, list[Snapshot]]:
    """Thread ``transition`` over ``events`` starting from ``initial_state``.

    ``transition(state, event) -> (new_state, snapshot)`` is called once
    per event, in order; returns the final state and the list of
    snapshots in event order (one per event, so ``len(snapshots) ==
    len(list(events))``).
    """
    state = initial_state
    snapshots: list[Snapshot] = []
    for event in events:
        state, snapshot = transition(state, event)
        snapshots.append(snapshot)
    return state, snapshots
