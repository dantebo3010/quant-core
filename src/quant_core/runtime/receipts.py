"""Runtime admission identity and receipt checks.

The StrategyBundle builder and validator may live in a separate distribution.
The runtime kernel intentionally consumes their JSON-shaped receipts instead of
depending on that package. This keeps the runtime usable by consumers that
already have their own bundle storage and loading implementation.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from quant_core.exceptions import QuantCoreError


class RuntimeAdmissionError(QuantCoreError):
    """A bundle cannot be loaded because its admission receipts are invalid."""


class RuntimeLoadError(QuantCoreError):
    """A consumer adapter could not be loaded after admission passed."""


class RuntimeExecutionError(QuantCoreError):
    """A consumer adapter failed while executing a request."""


_SHA256 = re.compile(r"^sha256:[0-9a-fA-F]{64}$")


@dataclass(frozen=True)
class BundleIdentity:
    """Immutable identity used by registry and runtime gates."""

    strategy_id: str
    strategy_version: str
    bundle_digest: str
    consumer_id: str

    def __post_init__(self) -> None:
        for name in ("strategy_id", "strategy_version", "consumer_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must not be empty")
        if not _SHA256.fullmatch(self.bundle_digest):
            raise ValueError("bundle_digest must use sha256:<64 hexadecimal characters>")


@dataclass(frozen=True)
class AdmissionReceipts:
    """The two receipts required before a consumer can execute a Bundle."""

    bundle_validation: Mapping[str, Any]
    consumer_integration: Mapping[str, Any]


class ReceiptGate:
    """Fail-closed verification of consumer-neutral admission receipts."""

    def verify(self, identity: BundleIdentity, receipts: AdmissionReceipts) -> None:
        self._require_pass(receipts.bundle_validation, "BundleValidationReceipt")
        self._require_pass(receipts.consumer_integration, "ConsumerIntegrationReceipt")

        self._match(
            receipts.bundle_validation,
            "BundleValidationReceipt",
            strategy_id=identity.strategy_id,
            strategy_version=identity.strategy_version,
            bundle_digest=identity.bundle_digest,
        )
        self._match(
            receipts.consumer_integration,
            "ConsumerIntegrationReceipt",
            consumer_id=identity.consumer_id,
            strategy_id=identity.strategy_id,
            strategy_version=identity.strategy_version,
            bundle_digest=identity.bundle_digest,
        )

    @staticmethod
    def _require_pass(receipt: Mapping[str, Any], kind: str) -> None:
        if receipt.get("status") != "PASS":
            raise RuntimeAdmissionError(f"{kind} status must be PASS")

    @staticmethod
    def _match(receipt: Mapping[str, Any], kind: str, **expected: str) -> None:
        for field, value in expected.items():
            actual = receipt.get(field)
            if actual != value:
                raise RuntimeAdmissionError(
                    f"{kind} {field} mismatch: expected {value!r}, got {actual!r}"
                )


__all__ = [
    "AdmissionReceipts",
    "BundleIdentity",
    "ReceiptGate",
    "RuntimeAdmissionError",
    "RuntimeExecutionError",
    "RuntimeLoadError",
]
