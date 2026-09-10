"""Consumer-neutral runtime orchestration."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from .receipts import (
    AdmissionReceipts,
    BundleIdentity,
    ReceiptGate,
    RuntimeExecutionError,
    RuntimeLoadError,
)

AdapterT = TypeVar("AdapterT", bound=Callable[[Any, Any], Any])
RequestT = TypeVar("RequestT")
ContextT = TypeVar("ContextT")


@dataclass(frozen=True)
class LoadedStrategy(Generic[AdapterT]):
    """A consumer-normalized adapter bound to an admitted Bundle identity."""

    identity: BundleIdentity
    adapter: AdapterT


class RuntimeKernel:
    """Small fail-closed kernel shared by different strategy consumers.

    The loader and adapter belong to the consumer. The kernel only establishes
    the invariant that an admitted identity is attached to the callable before
    execution. The adapter receives consumer-owned request and context objects
    and returns a consumer-owned result object unchanged.
    """

    def __init__(self, gate: ReceiptGate | None = None) -> None:
        self._gate = gate or ReceiptGate()

    def verify(self, identity: BundleIdentity, receipts: AdmissionReceipts) -> None:
        """Verify both receipts without importing or executing strategy code."""

        self._gate.verify(identity, receipts)

    def load(
        self,
        identity: BundleIdentity,
        loader: Callable[[], AdapterT],
        receipts: AdmissionReceipts,
    ) -> LoadedStrategy[AdapterT]:
        """Verify receipts, then ask the consumer to load its adapter."""

        self.verify(identity, receipts)
        try:
            adapter = loader()
        except Exception as exc:
            raise RuntimeLoadError(
                f"failed to load admitted strategy {identity.strategy_id}/{identity.strategy_version}"
            ) from exc
        if not callable(adapter):
            raise RuntimeLoadError("consumer loader must return a callable adapter")
        return LoadedStrategy(identity=identity, adapter=adapter)

    def execute(
        self,
        loaded: LoadedStrategy[AdapterT],
        request: RequestT,
        context: ContextT,
    ) -> Any:
        """Invoke a previously admitted consumer adapter.

        Request, context, and result types remain entirely owned by the
        consumer. Runtime errors are annotated with strategy identity while
        preserving the original exception as __cause__.
        """

        try:
            return loaded.adapter(request, context)
        except Exception as exc:
            identity = loaded.identity
            raise RuntimeExecutionError(
                f"strategy execution failed for {identity.strategy_id}/{identity.strategy_version}"
            ) from exc


__all__ = ["LoadedStrategy", "RuntimeKernel"]
