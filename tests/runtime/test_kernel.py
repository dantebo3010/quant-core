from __future__ import annotations

import pytest

from quant_core.runtime import (
    AdmissionReceipts,
    BundleIdentity,
    RuntimeAdmissionError,
    RuntimeExecutionError,
    RuntimeKernel,
)


def _identity() -> BundleIdentity:
    return BundleIdentity(
        strategy_id="etf_momentum_return",
        strategy_version="2.0.0",
        bundle_digest="sha256:" + "a" * 64,
        consumer_id="etf",
    )


def _receipts(identity: BundleIdentity) -> AdmissionReceipts:
    return AdmissionReceipts(
        bundle_validation={
            "status": "PASS",
            "strategy_id": identity.strategy_id,
            "strategy_version": identity.strategy_version,
            "bundle_digest": identity.bundle_digest,
        },
        consumer_integration={
            "status": "PASS",
            "consumer_id": identity.consumer_id,
            "strategy_id": identity.strategy_id,
            "strategy_version": identity.strategy_version,
            "bundle_digest": identity.bundle_digest,
        },
    )


def test_kernel_verifies_before_calling_loader() -> None:
    identity = _identity()
    called = False

    def loader():
        nonlocal called
        called = True
        return lambda request, context: {"request": request, "context": context}

    receipts = _receipts(identity)
    bad_receipts = AdmissionReceipts(
        bundle_validation={**receipts.bundle_validation, "status": "FAIL"},
        consumer_integration=receipts.consumer_integration,
    )

    with pytest.raises(RuntimeAdmissionError):
        RuntimeKernel().load(identity, loader, bad_receipts)
    assert called is False


def test_kernel_preserves_consumer_owned_request_and_result() -> None:
    identity = _identity()
    request = {"trade_date": "2026-09-10", "assets": ["510300"]}
    context = object()

    def adapter(incoming_request, incoming_context):
        return {
            "kind": "target_portfolio_intent",
            "request": incoming_request,
            "context": incoming_context,
        }

    loaded = RuntimeKernel().load(identity, lambda: adapter, _receipts(identity))
    result = RuntimeKernel().execute(loaded, request, context)

    assert result["kind"] == "target_portfolio_intent"
    assert result["request"] is request
    assert result["context"] is context


def test_kernel_wraps_adapter_failure_with_identity() -> None:
    identity = _identity()

    def adapter(request, context):
        raise ValueError("consumer contract failure")

    loaded = RuntimeKernel().load(identity, lambda: adapter, _receipts(identity))
    with pytest.raises(RuntimeExecutionError, match="etf_momentum_return/2.0.0") as error:
        RuntimeKernel().execute(loaded, object(), object())
    assert isinstance(error.value.__cause__, ValueError)
