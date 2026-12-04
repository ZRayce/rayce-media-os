from __future__ import annotations

import re
import threading
import time
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from threading import Event
from typing import Mapping
from urllib.parse import quote, urlsplit

import httpx

from app.config import Settings
from app.providers.llm.base import (
    _ADAPTER_RECEIPT_TOKEN,
    BillingDeniedError,
    BillingEligibility,
    CostStatus,
    EndpointPricingSnapshot,
    FreeEligibilityReceipt,
    LLMExecutionRequest,
    PricingEvidence,
    PricingEvidenceExpiredError,
    PricingEvidenceUnavailableError,
    ProviderAuthError,
    ProviderBadRequestError,
    ProviderConnectError,
    ProviderExecutionResult,
    ProviderHealthSnapshot,
    ProviderInsufficientCreditsError,
    ProviderInvalidResponseError,
    ProviderRateLimitError,
    ProviderServerError,
    ProviderTimeoutError,
    ProviderUsageMetadata,
    parse_strict_decimal,
)

_ENDPOINT_SLUG_PATTERN = re.compile(
    r"^[a-z0-9][a-z0-9_-]*(?:/[a-z0-9][a-z0-9_-]*)*$"
)
_ROUTING_SUFFIXES = (":online", ":nitro", ":floor")
_USAGE_EVIDENCE_KEYS = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "cost",
    "cost_details",
    "prompt_tokens_details",
    "completion_tokens_details",
)


class OpenRouterFreeAdapter:
    provider_name = "openrouter"

    def __init__(
        self,
        settings: Settings,
        *,
        client: httpx.Client | None = None,
    ) -> None:
        parsed_base_url = urlsplit(settings.openrouter_base_url)
        if (
            parsed_base_url.scheme != "https"
            or parsed_base_url.hostname != "openrouter.ai"
            or parsed_base_url.port not in (None, 443)
            or parsed_base_url.username is not None
            or parsed_base_url.password is not None
            or parsed_base_url.path.rstrip("/") != "/api/v1"
            or parsed_base_url.query
            or parsed_base_url.fragment
        ):
            raise ValueError("OPENROUTER_BASE_URL must be the official HTTPS API URL.")
        self._settings = settings
        self._api_key = settings.openrouter_api_key.get_secret_value().strip()
        self._owns_client = client is None
        self._client = client or httpx.Client(
            base_url=settings.openrouter_base_url.rstrip("/") + "/",
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            timeout=httpx.Timeout(settings.llm_timeout_seconds),
            follow_redirects=False,
        )
        self._cache: OrderedDict[str, FreeEligibilityReceipt] = OrderedDict()
        self._cache_lock = threading.RLock()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def verify_free_eligibility(
        self,
        requested_model: str | None,
    ) -> FreeEligibilityReceipt:
        model_id = (requested_model or self._settings.openrouter_model).strip()
        self._validate_model_id(model_id)
        if not self._api_key:
            raise ProviderAuthError("OpenRouter API key is not configured.")

        now = datetime.now(timezone.utc)
        with self._cache_lock:
            cached = self._cache.get(model_id)
            if cached is not None:
                try:
                    cached.assert_trusted_and_fresh(now)
                except PricingEvidenceExpiredError:
                    del self._cache[model_id]
                else:
                    self._cache.move_to_end(model_id)
                    return cached

        receipt = self._fetch_pricing_evidence(model_id, now)
        with self._cache_lock:
            self._cache[model_id] = receipt
            self._cache.move_to_end(model_id)
            while len(self._cache) > self._settings.openrouter_pricing_cache_max_entries:
                self._cache.popitem(last=False)
        return receipt

    def execute(
        self,
        request: LLMExecutionRequest,
        receipt: FreeEligibilityReceipt,
        timeout_seconds: float,
        cancel_event: Event | None = None,
    ) -> ProviderExecutionResult:
        receipt.assert_trusted_and_fresh(datetime.now(timezone.utc))
        model_id = request.requested_model or self._settings.openrouter_model
        if model_id != receipt.pinned_model_id:
            raise BillingDeniedError("Pricing receipt is for a different model.")
        if cancel_event is not None and cancel_event.is_set():
            raise ProviderConnectError("Request was cancelled before dispatch.")

        started = time.monotonic()
        body = {
            "model": model_id,
            "messages": [
                {"role": message.role, "content": message.content}
                for message in request.messages
            ],
            "max_tokens": request.max_output_tokens,
            "temperature": request.temperature,
            "provider": {
                "only": list(receipt.allowed_endpoint_slugs),
                "allow_fallbacks": False,
            },
        }
        try:
            response = self._client.post(
                "chat/completions",
                json=body,
                timeout=httpx.Timeout(timeout_seconds),
            )
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise ProviderConnectError("OpenRouter connection failed before send.") from exc
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError("OpenRouter request timed out.") from exc
        except httpx.TransportError as exc:
            raise ProviderServerError("OpenRouter transport outcome is ambiguous.") from exc

        headers = self._rate_limit_headers(response.headers)
        if response.status_code == 402:
            raise ProviderInsufficientCreditsError(
                "OpenRouter reported insufficient credits.",
                status_code=402,
            )
        if response.status_code in {401, 403}:
            raise ProviderAuthError(
                "OpenRouter rejected the configured credentials or request.",
                status_code=response.status_code,
            )
        if response.status_code == 429:
            raise ProviderRateLimitError(
                "OpenRouter rate limit was reached.",
                status_code=429,
                retry_after_seconds=self._retry_after(response.headers),
            )
        if response.status_code == 400:
            raise ProviderBadRequestError(
                "OpenRouter rejected the completion request.",
                status_code=400,
            )
        if response.status_code >= 500:
            raise ProviderServerError(
                "OpenRouter returned a server error.",
                status_code=response.status_code,
                retry_after_seconds=(
                    self._retry_after(response.headers)
                    if response.status_code == 503
                    else None
                ),
            )
        if response.status_code >= 400:
            raise ProviderBadRequestError(
                "OpenRouter rejected the completion request.",
                status_code=response.status_code,
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise ProviderInvalidResponseError(
                "OpenRouter returned invalid JSON.",
                status_code=response.status_code,
            ) from exc
        if not isinstance(payload, dict):
            raise ProviderInvalidResponseError("OpenRouter response must be an object.")

        returned_model = payload.get("model")
        if not isinstance(returned_model, str) or not returned_model:
            returned_model = None
        model_mismatch = returned_model != model_id

        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ProviderInvalidResponseError(
                "OpenRouter response has no completion choices.",
                status_code=response.status_code,
            )
        first_choice = choices[0]
        message = first_choice.get("message") if isinstance(first_choice, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise ProviderInvalidResponseError(
                "OpenRouter response content is not plain text.",
                status_code=response.status_code,
            )

        usage = self._parse_usage(payload.get("usage"), model_mismatch)
        return ProviderExecutionResult(
            provider_name=self.provider_name,
            requested_model_id=model_id,
            returned_model_id=returned_model,
            content=content,
            usage=usage,
            pricing_evidence=receipt.pricing_evidence,
            http_status=response.status_code,
            latency_ms=max(0, int((time.monotonic() - started) * 1000)),
            rate_limit_headers=headers,
            model_mismatch=model_mismatch,
        )

    def check_health(self) -> ProviderHealthSnapshot:
        healthy = bool(self._api_key)
        return ProviderHealthSnapshot(
            healthy=healthy,
            checked_at_utc=datetime.now(timezone.utc),
            reason=None if healthy else "api_key_missing",
        )

    def _fetch_pricing_evidence(
        self,
        model_id: str,
        now: datetime,
    ) -> FreeEligibilityReceipt:
        author, slug = model_id.split("/", maxsplit=1)
        encoded_model = f"{quote(author, safe='')}/{quote(slug, safe='')}"
        try:
            response = self._client.get(f"models/{encoded_model}/endpoints")
        except httpx.TransportError as exc:
            raise PricingEvidenceUnavailableError(
                "OpenRouter pricing endpoint could not be reached."
            ) from exc

        if response.status_code == 429:
            raise ProviderRateLimitError(
                "OpenRouter pricing catalog rate limit was reached.",
                status_code=429,
                retry_after_seconds=self._retry_after(response.headers),
            )
        if response.status_code in {401, 403}:
            raise ProviderAuthError(
                "OpenRouter rejected the pricing catalog request.",
                status_code=response.status_code,
            )
        if response.status_code >= 400:
            raise PricingEvidenceUnavailableError(
                "OpenRouter pricing endpoint returned an error."
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise PricingEvidenceUnavailableError(
                "OpenRouter pricing endpoint returned invalid JSON."
            ) from exc

        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, dict):
            raise PricingEvidenceUnavailableError(
                "OpenRouter pricing response has an invalid data object."
            )
        response_model = data.get("id")
        expected_model = model_id.removesuffix(":free")
        if response_model != expected_model:
            raise PricingEvidenceUnavailableError(
                "OpenRouter pricing response did not match the pinned model."
            )
        endpoints = data.get("endpoints")
        if not isinstance(endpoints, list) or not endpoints:
            raise PricingEvidenceUnavailableError(
                "OpenRouter returned no endpoint pricing evidence."
            )

        endpoint_groups: dict[str, list[dict[str, object]]] = {}
        for endpoint in endpoints:
            if not isinstance(endpoint, dict):
                raise PricingEvidenceUnavailableError(
                    "OpenRouter returned a malformed endpoint record."
                )
            status = endpoint.get("status")
            if isinstance(status, bool) or not isinstance(status, int):
                raise PricingEvidenceUnavailableError(
                    "OpenRouter endpoint availability status is unknown."
                )
            if status != 0:
                continue
            endpoint_slug = endpoint.get("tag")
            if not isinstance(endpoint_slug, str) or not _ENDPOINT_SLUG_PATTERN.fullmatch(
                endpoint_slug
            ):
                continue
            endpoint_model = endpoint.get("model_id")
            if endpoint_model != expected_model:
                continue
            endpoint_groups.setdefault(endpoint_slug, []).append(endpoint)

        allowed_slugs: list[str] = []
        snapshots: list[EndpointPricingSnapshot] = []
        for endpoint_slug, group in sorted(endpoint_groups.items()):
            parsed_group: list[EndpointPricingSnapshot] = []
            group_is_zero = True
            for endpoint in group:
                pricing = endpoint.get("pricing")
                if not isinstance(pricing, dict) or not {
                    "prompt",
                    "completion",
                }.issubset(pricing):
                    group_is_zero = False
                    break
                try:
                    parsed_fields = {
                        str(key): str(parse_strict_decimal(value))
                        for key, value in pricing.items()
                    }
                except (TypeError, ValueError):
                    group_is_zero = False
                    break
                if any(Decimal(value) != Decimal("0") for value in parsed_fields.values()):
                    group_is_zero = False
                    break
                context_length = self._positive_int(endpoint.get("context_length"))
                max_completion_tokens = self._positive_int(
                    endpoint.get("max_completion_tokens")
                )
                if context_length is None or max_completion_tokens is None:
                    group_is_zero = False
                    break
                name = endpoint.get("name")
                parsed_group.append(
                    EndpointPricingSnapshot(
                        provider_slug=endpoint_slug.split("/", maxsplit=1)[0],
                        endpoint_slug=endpoint_slug,
                        endpoint_label=name if isinstance(name, str) else None,
                        context_length=context_length,
                        max_completion_tokens=max_completion_tokens,
                        pricing_fields=parsed_fields,
                        all_fields_zero=True,
                    )
                )
            if group_is_zero and parsed_group:
                allowed_slugs.append(endpoint_slug)
                snapshots.extend(parsed_group)

        if not allowed_slugs:
            raise BillingDeniedError(
                "No active, exactly pinned OpenRouter endpoint has all-zero pricing."
            )

        expires_at = now + timedelta(
            seconds=self._settings.openrouter_pricing_cache_ttl_seconds
        )
        evidence = PricingEvidence(
            source="openrouter:models_endpoints_api",
            verified_at_utc=now,
            expires_at_utc=expires_at,
            requested_model_id=model_id,
            verified_provider_slugs=tuple(
                sorted({slug.split("/", maxsplit=1)[0] for slug in allowed_slugs})
            ),
            endpoints_checked=tuple(snapshots),
            all_eligible_endpoints_zero=True,
            effective_context_tokens=min(
                item.context_length for item in snapshots
            ),
            effective_max_completion_tokens=min(
                item.max_completion_tokens for item in snapshots
            ),
        )
        receipt = FreeEligibilityReceipt(
            provider_name=self.provider_name,
            pinned_model_id=model_id,
            allowed_endpoint_slugs=tuple(allowed_slugs),
            eligibility=BillingEligibility.FREE_CONFIRMED,
            pricing_evidence=evidence,
            _issuer_token=_ADAPTER_RECEIPT_TOKEN,
        )
        receipt.assert_trusted_and_fresh(now)
        return receipt

    @staticmethod
    def _parse_usage(
        raw_usage: object,
        model_mismatch: bool,
    ) -> ProviderUsageMetadata:
        if not isinstance(raw_usage, dict):
            return ProviderUsageMetadata(
                input_tokens=None,
                output_tokens=None,
                cached_tokens=None,
                total_tokens=None,
                reported_cost_usd=None,
                cost_status=CostStatus.UNKNOWN,
                usage_anomaly_reason="missing_usage",
                raw_usage_evidence={},
            )

        evidence = {
            key: raw_usage[key]
            for key in _USAGE_EVIDENCE_KEYS
            if key in raw_usage
        }
        input_tokens = OpenRouterFreeAdapter._nonnegative_int(
            raw_usage.get("prompt_tokens")
        )
        output_tokens = OpenRouterFreeAdapter._nonnegative_int(
            raw_usage.get("completion_tokens")
        )
        total_tokens = OpenRouterFreeAdapter._nonnegative_int(
            raw_usage.get("total_tokens")
        )

        cached_tokens: int | None = None
        prompt_details = raw_usage.get("prompt_tokens_details")
        if prompt_details is not None:
            if not isinstance(prompt_details, dict):
                input_tokens = None
            else:
                cached_value = prompt_details.get("cached_tokens")
                if cached_value is not None:
                    cached_tokens = OpenRouterFreeAdapter._nonnegative_int(
                        cached_value
                    )
                    if cached_tokens is None:
                        input_tokens = None

        cost_value = raw_usage.get("cost")
        reported_cost: Decimal | None = None
        if cost_value is not None:
            try:
                reported_cost = parse_strict_decimal(cost_value)
            except ValueError:
                reported_cost = None
        unit_indicator_present = any(
            key in raw_usage for key in ("currency", "unit", "cost_unit")
        )

        tokens_consistent = (
            input_tokens is not None
            and output_tokens is not None
            and total_tokens is not None
            and total_tokens >= input_tokens + output_tokens
            and (cached_tokens is None or cached_tokens <= input_tokens)
        )
        if reported_cost is not None and reported_cost > 0:
            reported_cost = None
            cost_status = CostStatus.UNEXPECTED_CHARGE
            anomaly = "nonzero_reported_cost_unit_unverified"
        elif reported_cost is None:
            cost_status = CostStatus.UNKNOWN
            anomaly = "missing_or_malformed_cost"
        elif unit_indicator_present:
            cost_status = CostStatus.UNKNOWN
            anomaly = "unexpected_cost_unit"
        elif not tokens_consistent:
            cost_status = CostStatus.UNKNOWN
            anomaly = "inconsistent_token_usage"
        elif model_mismatch:
            cost_status = CostStatus.UNKNOWN
            anomaly = "model_mismatch"
        else:
            cost_status = CostStatus.VERIFIED_ZERO
            anomaly = None

        if cost_status is CostStatus.UNKNOWN:
            reported_cost = None
        return ProviderUsageMetadata(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
            total_tokens=total_tokens,
            reported_cost_usd=reported_cost,
            cost_status=cost_status,
            usage_anomaly_reason=anomaly,
            raw_usage_evidence=evidence,
        )

    @staticmethod
    def _nonnegative_int(value: object) -> int | None:
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
            or value > 2_147_483_647
        ):
            return None
        return value

    @staticmethod
    def _positive_int(value: object) -> int | None:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            return None
        return value

    @staticmethod
    def _rate_limit_headers(headers: httpx.Headers) -> Mapping[str, str]:
        names = {
            "retry-after",
            "x-ratelimit-limit",
            "x-ratelimit-remaining",
            "x-ratelimit-reset",
        }
        return {
            key.lower(): value
            for key, value in headers.items()
            if key.lower() in names
        }

    @staticmethod
    def _retry_after(headers: httpx.Headers) -> float | None:
        raw_value = headers.get("Retry-After")
        if raw_value is None:
            return None
        try:
            value = float(raw_value)
        except ValueError:
            return None
        if value < 0 or value != value or value == float("inf"):
            return None
        return value

    @staticmethod
    def _validate_model_id(model_id: str) -> None:
        if (
            not model_id
            or model_id == "openrouter/free"
            or model_id.startswith("~")
            or model_id.lower().endswith(_ROUTING_SUFFIXES)
            or model_id.count("/") != 1
            or not all(model_id.split("/", maxsplit=1))
            or len(model_id) > 160
        ):
            raise BillingDeniedError(
                "A concrete, non-router OpenRouter model ID is required."
            )
