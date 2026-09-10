"""Thin, consumer-neutral runtime kernel.

The runtime package is deliberately small. It verifies already-produced
StrategyBundle admission receipts, loads a consumer-provided adapter, and
invokes that adapter. It does not know ETF or SAA request/result schemas,
does not read files or network resources, and does not own scheduling,
accounts, persistence, or lifecycle state.
"""

from __future__ import annotations

from .kernel import LoadedStrategy, RuntimeKernel
from .receipts import (
    AdmissionReceipts,
    BundleIdentity,
    ReceiptGate,
    RuntimeAdmissionError,
    RuntimeExecutionError,
    RuntimeLoadError,
)

__all__ = [
    "AdmissionReceipts",
    "BundleIdentity",
    "LoadedStrategy",
    "ReceiptGate",
    "RuntimeAdmissionError",
    "RuntimeExecutionError",
    "RuntimeKernel",
    "RuntimeLoadError",
]
