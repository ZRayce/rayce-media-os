from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from threading import Event
from types import MappingProxyType
from typing import Literal, Mapping, Protocol
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, UUID4, field_validator, model_validator


_ADAPTER_RECEIPT_TOKEN = object()


class RequestCategory(StrEnum):
    INITIAL_POST_PRODUCTION = "INITIAL_POST_PRODUCTION"


class BillingEligibility(StrEnum):
    FREE_CONFIRMED = "FREE_CONFIRMED"
    DENIED_PAID = "DENIED_PAID"
    DENIED_UNKNOWN = "DENIED_UNKNOWN"


class CostStatus(StrEnum):
    VERIFIED_ZERO = "VERIFIED_ZERO"
    ESTIMATED = "ESTIMATED"
    UNKNOWN = "UNKNOWN"
    UNEXPECTED_CHARGE = "UNEXPECTED_CHARGE"


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    role: Literal["system", "user", "assistant"]
    content: str

    @field_validator("content")
    @classmethod
    def validate_content_bytes(cls, value: str) -> str:
        try:
            content_bytes = len(value.encode("utf-8"))
        except UnicodeEncodeError as exc:
            raise ValueError("Message content must be valid UTF-8 text.") from exc
        if content_bytes > 16_384:
            raise ValueError("Message content exceeds 16 KiB UTF-8.")
        return value


class LLMExecutionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: UUID4
    project_id: int | None = Field(default=None, ge=1, strict=True)
    request_category: RequestCategory
    messages: tuple[ChatMessage, ...] = Field(min_length=1, max_length=32)
    max_output_tokens: int = Field(ge=1, le=4096, strict=True)
    temperature: float = Field(ge=0.0, le=2.0, allow_inf_nan=False)
    provider_preference: Literal["openrouter"] = "openrouter"
    requested_model: str | None = Field(default=None, min_length=1, max_length=160)

    @field_validator("requested_model")
    @classmethod
    def validate_model_route(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        if not normalized:
            raise ValueError("requested_model must not be blank.")
        if normalized.lower().endswith(":online"):
            raise ValueError("Online and metered model variants are not allowed.")
        return normalized

    @model_validator(mode="after")
    def validate_total_utf8_bytes(self) -> LLMExecutionRequest:
        if (
            self.request_category is RequestCategory.INITIAL_POST_PRODUCTION
            and self.project_id is None
        ):
            raise ValueError(
                "INITIAL_POST_PRODUCTION requests require a project_id."
            )
        total_bytes = 0
        for message in self.messages:
            total_bytes += len(message.role.encode("utf-8"))
            total_bytes += len(message.content.encode("utf-8"))
        if total_bytes > 65_536:
            raise ValueError("Messages exceed 64 KiB total UTF-8 size.")
        return self

    def normalized_payload(self) -> dict[str, object]:
        return {
            "project_id": self.project_id,
            "request_category": self.request_category.value,
            "provider_preference": self.provider_preference,
            "requested_model": self.requested_model,
            "messages": [
                {"role": message.role, "content": message.content}
                for message in self.messages
            ],
            "max_output_tokens": self.max_output_tokens,
            "temperature": self.temperature,
        }


@dataclass(frozen=True)
class EndpointPricingSnapshot:
    provider_slug: str
    endpoint_slug: str
    endpoint_label: str | None
    context_length: int
    max_completion_tokens: int
    pricing_fields: Mapping[str, str]
    all_fields_zero: bool

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "pricing_fields",
            MappingProxyType(dict(self.pricing_fields)),
        )


@dataclass(frozen=True)
class PricingEvidence:
    source: str
    verified_at_utc: datetime
    expires_at_utc: datetime
    requested_model_id: str
    verified_provider_slugs: tuple[str, ...]
    endpoints_checked: tuple[EndpointPricingSnapshot, ...]
    all_eligible_endpoints_zero: bool
    effective_context_tokens: int
    effective_max_completion_tokens: int


@dataclass(frozen=True)
class FreeEligibilityReceipt:
    provider_name: str
    pinned_model_id: str
    allowed_endpoint_slugs: tuple[str, ...]
    eligibility: BillingEligibility
    pricing_evidence: PricingEvidence
    _issuer_token: object = field(repr=False, compare=False)

    def assert_trusted_and_fresh(self, now_utc: datetime) -> None:
        if self._issuer_token is not _ADAPTER_RECEIPT_TOKEN:
            raise UntrustedReceiptError("Eligibility receipt was not issued by adapter.")
        if self.eligibility is not BillingEligibility.FREE_CONFIRMED:
            raise BillingDeniedError("Provider eligibility is not free-confirmed.")
        if not self.allowed_endpoint_slugs:
            raise BillingDeniedError("No verified provider endpoint is eligible.")
        evidence = self.pricing_evidence
        if not evidence.all_eligible_endpoints_zero:
            raise BillingDeniedError("Pricing evidence did not verify zero pricing.")
        if now_utc.tzinfo is None or evidence.expires_at_utc.tzinfo is None:
            raise PricingEvidenceExpiredError("Pricing evidence timestamps must be UTC-aware.")
        if now_utc >= evidence.expires_at_utc:
            raise PricingEvidenceExpiredError("Provider pricing evidence has expired.")
        if evidence.requested_model_id != self.pinned_model_id:
            raise BillingDeniedError("Pricing evidence model does not match the request.")
        if not set(self.allowed_endpoint_slugs).issubset(
            {item.endpoint_slug for item in evidence.endpoints_checked}
        ):
            raise BillingDeniedError("Receipt contains an unverified endpoint slug.")
        for endpoint in evidence.endpoints_checked:
            if not endpoint.all_fields_zero:
                raise BillingDeniedError("Receipt contains a nonzero endpoint.")
            if not {"prompt", "completion"}.issubset(endpoint.pricing_fields):
                raise BillingDeniedError("Required endpoint pricing fields are missing.")
            for raw_value in endpoint.pricing_fields.values():
                if parse_strict_decimal(raw_value) != Decimal("0"):
                    raise BillingDeniedError("Endpoint pricing is not exactly zero.")


@dataclass(frozen=True)
class ProviderUsageMetadata:
    input_tokens: int | None
    output_tokens: int | None
    cached_tokens: int | None
    total_tokens: int | None
    reported_cost_usd: Decimal | None
    cost_status: CostStatus
    usage_anomaly_reason: str | None
    raw_usage_evidence: Mapping[str, object]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "raw_usage_evidence",
            MappingProxyType(dict(self.raw_usage_evidence)),
        )


@dataclass(frozen=True)
class ProviderExecutionResult:
    provider_name: str
    requested_model_id: str
    returned_model_id: str | None
    content: str
    usage: ProviderUsageMetadata
    pricing_evidence: PricingEvidence
    http_status: int
    latency_ms: int
    rate_limit_headers: Mapping[str, str]
    model_mismatch: bool


@dataclass(frozen=True)
class ProviderHealthSnapshot:
    healthy: bool
    checked_at_utc: datetime
    reason: str | None = None


@dataclass(frozen=True)
class IdempotentReplayResult:
    request_id: UUID
    status: str
    provider_name: str
    requested_model_id: str
    actual_model_id: str | None
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    cost_status: CostStatus


class ProviderError(Exception):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after_seconds = retry_after_seconds


class PreDispatchRejectedError(ProviderError):
    pass


class PricingEvidenceUnavailableError(PreDispatchRejectedError):
    pass


class BillingDeniedError(PreDispatchRejectedError):
    pass


class UntrustedReceiptError(BillingDeniedError):
    pass


class PricingEvidenceExpiredError(BillingDeniedError):
    pass


class ProviderConnectError(ProviderError):
    pass


class ProviderInsufficientCreditsError(ProviderError):
    pass


class ProviderAuthError(ProviderError):
    pass


class ProviderBadRequestError(ProviderError):
    pass


class ProviderRateLimitError(ProviderError):
    pass


class ProviderServerError(ProviderError):
    pass


class ProviderTimeoutError(ProviderError):
    pass


class ProviderInvalidResponseError(ProviderError):
    pass


class LLMProvider(Protocol):
    @property
    def provider_name(self) -> str: ...

    def verify_free_eligibility(
        self,
        requested_model: str | None,
    ) -> FreeEligibilityReceipt: ...

    def execute(
        self,
        request: LLMExecutionRequest,
        receipt: FreeEligibilityReceipt,
        timeout_seconds: float,
        cancel_event: Event | None = None,
    ) -> ProviderExecutionResult: ...

    def check_health(self) -> ProviderHealthSnapshot: ...


def parse_strict_decimal(raw_value: object) -> Decimal:
    if isinstance(raw_value, bool) or not isinstance(raw_value, (str, int, float)):
        raise ValueError("Pricing values must be numeric strings or JSON numbers.")
    try:
        value = Decimal(str(raw_value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError("Pricing value is not a valid decimal.") from exc
    if not value.is_finite() or value < 0:
        raise ValueError("Pricing value must be finite and non-negative.")
    return value
