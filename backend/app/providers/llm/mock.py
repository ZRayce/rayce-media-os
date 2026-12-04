from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from threading import Event

from app.config import Settings
from app.providers.llm.base import (
    _ADAPTER_RECEIPT_TOKEN,
    BillingEligibility,
    BillingDeniedError,
    CostStatus,
    EndpointPricingSnapshot,
    FreeEligibilityReceipt,
    LLMExecutionRequest,
    PricingEvidence,
    ProviderConnectError,
    ProviderError,
    ProviderExecutionResult,
    ProviderHealthSnapshot,
    ProviderUsageMetadata,
)


class MockLLMProvider:
    provider_name = "mock"

    def __init__(
        self,
        settings: Settings,
        *,
        response_content: str = "Mock completion",
        usage: ProviderUsageMetadata | None = None,
        returned_model_id: str | None = None,
        failures: tuple[ProviderError, ...] = (),
        started_event: threading.Event | None = None,
        release_event: threading.Event | None = None,
    ) -> None:
        if settings.app_env != "test":
            raise RuntimeError("MockLLMProvider is available only in app_env=test.")
        self._response_content = response_content
        self._usage = usage or ProviderUsageMetadata(
            input_tokens=4,
            output_tokens=3,
            cached_tokens=0,
            total_tokens=7,
            reported_cost_usd=Decimal("0"),
            cost_status=CostStatus.VERIFIED_ZERO,
            usage_anomaly_reason=None,
            raw_usage_evidence={
                "prompt_tokens": 4,
                "completion_tokens": 3,
                "total_tokens": 7,
                "cost": "0",
            },
        )
        self._returned_model_id = returned_model_id
        self._failures = list(failures)
        self._started_event = started_event
        self._release_event = release_event
        self._calls = 0
        self._lock = threading.Lock()

    @property
    def calls(self) -> int:
        with self._lock:
            return self._calls

    def verify_free_eligibility(
        self,
        requested_model: str | None,
    ) -> FreeEligibilityReceipt:
        model_id = requested_model or "test/mock:free"
        now = datetime.now(timezone.utc)
        endpoint = EndpointPricingSnapshot(
            provider_slug="mock",
            endpoint_slug="mock/free",
            endpoint_label="Deterministic test provider",
            context_length=32_768,
            max_completion_tokens=4_096,
            pricing_fields={"prompt": "0", "completion": "0"},
            all_fields_zero=True,
        )
        evidence = PricingEvidence(
            source="test:mock_provider",
            verified_at_utc=now,
            expires_at_utc=now + timedelta(minutes=15),
            requested_model_id=model_id,
            verified_provider_slugs=("mock",),
            endpoints_checked=(endpoint,),
            all_eligible_endpoints_zero=True,
            effective_context_tokens=endpoint.context_length,
            effective_max_completion_tokens=endpoint.max_completion_tokens,
        )
        return FreeEligibilityReceipt(
            provider_name=self.provider_name,
            pinned_model_id=model_id,
            allowed_endpoint_slugs=("mock/free",),
            eligibility=BillingEligibility.FREE_CONFIRMED,
            pricing_evidence=evidence,
            _issuer_token=_ADAPTER_RECEIPT_TOKEN,
        )

    def execute(
        self,
        request: LLMExecutionRequest,
        receipt: FreeEligibilityReceipt,
        timeout_seconds: float,
        cancel_event: Event | None = None,
    ) -> ProviderExecutionResult:
        receipt.assert_trusted_and_fresh(datetime.now(timezone.utc))
        if (
            request.requested_model is not None
            and request.requested_model != receipt.pinned_model_id
        ):
            raise BillingDeniedError("Mock pricing receipt does not match the model.")
        with self._lock:
            self._calls += 1
            failure = self._failures.pop(0) if self._failures else None
        if self._started_event is not None:
            self._started_event.set()
        if self._release_event is not None:
            self._release_event.wait(timeout_seconds)
        if cancel_event is not None and cancel_event.is_set():
            raise ProviderConnectError("Mock call cancelled before completion.")
        if failure is not None:
            raise failure

        model_id = receipt.pinned_model_id
        returned_model_id = self._returned_model_id or model_id
        return ProviderExecutionResult(
            provider_name=self.provider_name,
            requested_model_id=model_id,
            returned_model_id=returned_model_id,
            content=self._response_content,
            usage=self._usage,
            pricing_evidence=receipt.pricing_evidence,
            http_status=200,
            latency_ms=0,
            rate_limit_headers={},
            model_mismatch=returned_model_id != model_id,
        )

    def check_health(self) -> ProviderHealthSnapshot:
        return ProviderHealthSnapshot(
            healthy=True,
            checked_at_utc=datetime.now(timezone.utc),
        )
