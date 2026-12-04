from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import random
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from threading import Event
from typing import Callable
from uuid import UUID

from fastapi import Request
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.config import (
    RESERVATION_LEASE_MARGIN_SECONDS,
    Settings,
    configure_logging,
    get_settings,
)
from app.db.models import (
    ContentProject,
    LLMBudgetLock,
    LLMBudgetReservation,
    LLMLedgerAdjustment,
    LLMRequestAttempt,
    LLMUsageLedger,
    UserSettings,
    utcnow,
)
from app.providers.llm.base import (
    BillingDeniedError,
    CostStatus,
    FreeEligibilityReceipt,
    IdempotentReplayResult,
    LLMExecutionRequest,
    LLMProvider,
    PricingEvidence,
    PreDispatchRejectedError,
    ProviderAuthError,
    ProviderBadRequestError,
    ProviderConnectError,
    ProviderError,
    ProviderExecutionResult,
    ProviderInsufficientCreditsError,
    ProviderRateLimitError,
    ProviderServerError,
)
from app.providers.llm.mock import MockLLMProvider
from app.providers.llm.openrouter import OpenRouterFreeAdapter

logger = logging.getLogger(__name__)

ACTIVE_RESERVATION_STATES = ("RESERVED", "NEEDS_RECONCILIATION")
COUNTED_ATTEMPT_STATES = (
    "RESERVED",
    "SUBMITTED_TO_PROVIDER",
    "SUCCEEDED",
    "REJECTED_BY_PROVIDER",
    "UNKNOWN_EXECUTION_OUTCOME",
    "RECOVERED_EXPIRED",
)
MAX_CONTEXT_TOKENS = 24_576
MAX_RETRIES = 1
POST_DISPATCH_DB_RETRIES = (0.25, 0.5)


class BudgetGuardError(RuntimeError):
    pass


class BudgetGuardUnavailableError(BudgetGuardError):
    pass


class AuthoritativeSettingsMissingError(BudgetGuardError):
    pass


class CircuitBreakerOpenError(BudgetGuardError):
    pass


class ProviderCooldownError(BudgetGuardError):
    pass


class BudgetLimitExceededError(BudgetGuardError):
    pass


class RequestContextLimitError(BudgetGuardError):
    pass


class IdempotencyConflictError(BudgetGuardError):
    pass


class DuplicateInFlightOrAmbiguousRequestError(BudgetGuardError):
    pass


class DuplicateFailedRequestError(BudgetGuardError):
    pass


class NeedsReconciliationError(BudgetGuardError):
    pass


class ReconciliationError(BudgetGuardError):
    pass


@dataclass(frozen=True)
class _TransactionOneOutcome:
    reservation_id: int | None = None
    attempt_id: int | None = None
    replay: IdempotentReplayResult | None = None
    denial: BudgetGuardError | None = None


class _ProviderRegistry:
    def __init__(
        self,
        settings: Settings,
        provider: LLMProvider | None = None,
    ) -> None:
        if provider is not None:
            self._provider = provider
        elif settings.app_env == "test":
            self._provider = MockLLMProvider(settings)
        else:
            self._provider = OpenRouterFreeAdapter(settings)

    def get(self, provider_name: str) -> LLMProvider:
        if provider_name != "openrouter":
            raise BillingDeniedError("Phase 3 has no provider fallback chain.")
        return self._provider

    @property
    def provider(self) -> LLMProvider:
        return self._provider

    def close(self) -> None:
        if isinstance(self._provider, OpenRouterFreeAdapter):
            self._provider.close()


class BudgetGuard:
    def __init__(
        self,
        session_factory: sessionmaker[Session],
        settings: Settings,
        *,
        provider: LLMProvider | None = None,
        sleep: Callable[[float], None] = time.sleep,
        jitter: Callable[[float, float], float] = random.uniform,
    ) -> None:
        self._session_factory = session_factory
        self._settings = settings
        self._providers = _ProviderRegistry(settings, provider)
        self._sleep = sleep
        self._jitter = jitter

    def close(self) -> None:
        self._providers.close()

    def startup_check(self) -> bool:
        now = utcnow()
        try:
            with self._session_factory() as session, session.begin():
                lock = session.scalar(
                    select(LLMBudgetLock)
                    .where(LLMBudgetLock.lock_key == "global_llm")
                    .with_for_update()
                )
                if lock is None:
                    logger.warning("llm_startup_check_failed reason=budget_lock_missing")
                    return False
                self._sweep_expired_reservations(session, lock, now)
                settings_row = session.get(UserSettings, 1)
                if settings_row is None:
                    logger.warning(
                        "llm_startup_check_failed reason=singleton_settings_missing"
                    )
                    return False
                return True
        except SQLAlchemyError:
            logger.warning("llm_startup_check_failed reason=database_unavailable")
            return False

    def execute_guarded(
        self,
        request: LLMExecutionRequest,
        *,
        cancel_event: Event | None = None,
    ) -> ProviderExecutionResult | IdempotentReplayResult:
        normalized_request = LLMExecutionRequest.model_validate(
            request.model_dump() if isinstance(request, LLMExecutionRequest) else request
        )
        model_id = (
            normalized_request.requested_model or self._settings.openrouter_model
        )
        started = time.monotonic()
        hard_timeout = min(self._settings.llm_timeout_seconds, 45)
        deadline = started + hard_timeout
        provider = self._providers.get(normalized_request.provider_preference)

        if not self._settings.openrouter_enabled and self._settings.app_env != "test":
            error = BillingDeniedError("OpenRouter is disabled by configuration.")
            self._record_denial(normalized_request, model_id, error, None)
            raise error

        try:
            receipt = provider.verify_free_eligibility(
                normalized_request.requested_model
            )
            receipt.assert_trusted_and_fresh(utcnow())
        except ProviderError as exc:
            self._record_denial(normalized_request, model_id, exc, None)
            raise

        estimated_input_tokens = estimate_input_tokens(normalized_request)
        maximum_context = min(
            receipt.pricing_evidence.effective_context_tokens,
            MAX_CONTEXT_TOKENS,
        )
        if (
            normalized_request.max_output_tokens
            > receipt.pricing_evidence.effective_max_completion_tokens
            or estimated_input_tokens + normalized_request.max_output_tokens
            > maximum_context
        ):
            error = RequestContextLimitError(
                "Request exceeds the verified provider context limit."
            )
            self._record_denial(normalized_request, model_id, error, receipt.pricing_evidence)
            raise error

        if deadline - time.monotonic() <= 0:
            error = BudgetGuardError("Request deadline elapsed before reservation.")
            self._record_denial(normalized_request, model_id, error, receipt.pricing_evidence)
            raise error

        outcome = self._reserve(
            normalized_request,
            model_id or receipt.pinned_model_id,
            receipt,
            estimated_input_tokens + normalized_request.max_output_tokens,
            self._payload_hash(normalized_request),
        )
        if outcome.replay is not None:
            return outcome.replay
        if outcome.denial is not None:
            raise outcome.denial
        if outcome.reservation_id is None or outcome.attempt_id is None:
            raise BudgetGuardUnavailableError(
                "Reservation transaction returned no usable reservation."
            )

        reservation_id = outcome.reservation_id
        attempt_id = outcome.attempt_id
        attempt_number = 1
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._finish_pre_dispatch_failure(
                    request=normalized_request,
                    receipt=receipt,
                    reservation_id=reservation_id,
                    attempt_id=attempt_id,
                    reason="deadline_before_dispatch",
                    retry_count=attempt_number - 1,
                )
                raise BudgetGuardError("Request deadline elapsed before dispatch.")
            try:
                receipt.assert_trusted_and_fresh(utcnow())
            except ProviderError as exc:
                self._finish_pre_dispatch_failure(
                    request=normalized_request,
                    receipt=receipt,
                    reservation_id=reservation_id,
                    attempt_id=attempt_id,
                    reason="pricing_receipt_expired",
                    retry_count=attempt_number - 1,
                )
                raise exc
            if cancel_event is not None and cancel_event.is_set():
                self._finish_pre_dispatch_failure(
                    request=normalized_request,
                    receipt=receipt,
                    reservation_id=reservation_id,
                    attempt_id=attempt_id,
                    reason="cancelled_before_dispatch",
                    retry_count=attempt_number - 1,
                )
                raise ProviderConnectError("Request cancelled before dispatch.")

            try:
                self._mark_submitted(
                    reservation_id,
                    attempt_id,
                    remaining_deadline_seconds=remaining,
                )
            except (CircuitBreakerOpenError, ProviderCooldownError):
                self._finish_pre_dispatch_failure(
                    request=normalized_request,
                    receipt=receipt,
                    reservation_id=reservation_id,
                    attempt_id=attempt_id,
                    reason="dispatch_authorization_denied",
                    retry_count=attempt_number - 1,
                )
                raise
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._mark_pre_send_failure(
                    attempt_id,
                    "deadline_elapsed_after_dispatch_authorization",
                )
                self._finish_pre_dispatch_failure(
                    request=normalized_request,
                    receipt=receipt,
                    reservation_id=reservation_id,
                    attempt_id=attempt_id,
                    reason="deadline_before_provider_send",
                    retry_count=attempt_number - 1,
                )
                raise BudgetGuardError("Request deadline elapsed before dispatch.")
            try:
                result = provider.execute(
                    normalized_request,
                    receipt,
                    timeout_seconds=remaining,
                    cancel_event=cancel_event,
                )
            except ProviderConnectError as exc:
                self._mark_pre_send_failure(attempt_id, "connect_error")
                if (
                    attempt_number < MAX_RETRIES + 1
                    and deadline - time.monotonic() >= 10
                ):
                    next_attempt_id = self._create_retry_attempt(
                        reservation_id,
                        attempt_number + 1,
                        remaining_deadline_seconds=deadline - time.monotonic(),
                    )
                    if next_attempt_id is not None:
                        attempt_number += 1
                        attempt_id = next_attempt_id
                        self._sleep(min(1.0 + self._jitter(0.0, 0.5), deadline - time.monotonic()))
                        continue
                self._finish_pre_dispatch_failure(
                    request=normalized_request,
                    receipt=receipt,
                    reservation_id=reservation_id,
                    attempt_id=attempt_id,
                    reason="pre_send_connect_failure",
                    retry_count=attempt_number - 1,
                )
                raise exc
            except PreDispatchRejectedError as exc:
                self._mark_pre_send_failure(attempt_id, "pre_dispatch_rejected")
                self._finish_pre_dispatch_failure(
                    request=normalized_request,
                    receipt=receipt,
                    reservation_id=reservation_id,
                    attempt_id=attempt_id,
                    reason="provider_pre_dispatch_rejected",
                    retry_count=attempt_number - 1,
                )
                raise exc
            except (
                ProviderBadRequestError,
                ProviderAuthError,
                ProviderInsufficientCreditsError,
                ProviderRateLimitError,
            ) as exc:
                self._finish_provider_rejection(
                    request=normalized_request,
                    receipt=receipt,
                    reservation_id=reservation_id,
                    attempt_id=attempt_id,
                    attempt_number=attempt_number,
                    provider_error=exc,
                )
                raise
            except ProviderError as exc:
                self._finish_ambiguous_failure(
                    request=normalized_request,
                    receipt=receipt,
                    reservation_id=reservation_id,
                    attempt_id=attempt_id,
                    attempt_number=attempt_number,
                    reason=self._provider_error_code(exc),
                    provider_error=exc,
                )
                raise NeedsReconciliationError(
                    "Provider outcome requires operator reconciliation."
                ) from exc

            is_verified_zero = self._is_verified_zero(result, receipt)
            self._finish_result(
                request=normalized_request,
                receipt=receipt,
                reservation_id=reservation_id,
                attempt_id=attempt_id,
                attempt_number=attempt_number,
                result=result,
                settled=is_verified_zero,
                reason=None if is_verified_zero else self._result_anomaly(result),
            )
            if not is_verified_zero:
                raise NeedsReconciliationError(
                    "Provider result failed billing-integrity checks."
                )
            return result

    def _reserve(
        self,
        request: LLMExecutionRequest,
        model_id: str,
        receipt: FreeEligibilityReceipt,
        reserved_tokens: int,
        payload_hash: str,
    ) -> _TransactionOneOutcome:
        now = utcnow()
        request_id = str(request.request_id)
        try:
            with self._session_factory() as session, session.begin():
                lock = session.scalar(
                    select(LLMBudgetLock)
                    .where(LLMBudgetLock.lock_key == "global_llm")
                    .with_for_update()
                )
                if lock is None:
                    error = BudgetGuardUnavailableError(
                        "Global LLM budget lock is missing."
                    )
                    self._append_denied_ledger(
                        session, request, model_id, str(error), receipt.pricing_evidence
                    )
                    return _TransactionOneOutcome(denial=error)

                self._sweep_expired_reservations(session, lock, now)

                existing = session.scalar(
                    select(LLMBudgetReservation).where(
                        LLMBudgetReservation.request_id == request_id
                    )
                )
                if existing is not None:
                    if existing.payload_hash != payload_hash:
                        raise IdempotencyConflictError(
                            "request_id was previously used with a different payload."
                        )
                    if existing.status == "SETTLED":
                        ledger = session.scalar(
                            select(LLMUsageLedger).where(
                                LLMUsageLedger.reservation_id == existing.id
                            )
                        )
                        if ledger is None:
                            raise BudgetGuardUnavailableError(
                                "Settled reservation has no immutable ledger row."
                            )
                        return _TransactionOneOutcome(
                            replay=self._replay_result(existing, ledger)
                        )
                    if existing.status in ACTIVE_RESERVATION_STATES:
                        raise DuplicateInFlightOrAmbiguousRequestError(
                            "request_id is already reserved or needs reconciliation."
                        )
                    raise DuplicateFailedRequestError(
                        "request_id already belongs to a released request."
                    )

                settings_row = session.get(UserSettings, 1)
                if settings_row is None:
                    error = AuthoritativeSettingsMissingError(
                        "users_settings(id=1) is required for LLM execution."
                    )
                    self._append_denied_ledger(
                        session, request, model_id, "settings_missing", receipt.pricing_evidence
                    )
                    return _TransactionOneOutcome(denial=error)

                if lock.circuit_broken_at is not None:
                    error = CircuitBreakerOpenError(
                        "LLM circuit breaker is open pending operator reconciliation."
                    )
                    self._append_denied_ledger(
                        session, request, model_id, "circuit_breaker_open", receipt.pricing_evidence
                    )
                    return _TransactionOneOutcome(denial=error)
                if lock.cooldown_until is not None and _as_utc(lock.cooldown_until) > now:
                    error = ProviderCooldownError(
                        "Provider cooldown is active."
                    )
                    self._append_denied_ledger(
                        session, request, model_id, "provider_cooldown", receipt.pricing_evidence
                    )
                    return _TransactionOneOutcome(denial=error)

                project_id = self._valid_project_id(session, request.project_id)
                if request.project_id is not None and project_id is None:
                    error = BudgetLimitExceededError("unknown_project")
                    self._append_denied_ledger(
                        session,
                        request,
                        model_id,
                        "unknown_project",
                        receipt.pricing_evidence,
                    )
                    return _TransactionOneOutcome(denial=error)
                denial_reason = self._budget_denial_reason(
                    session=session,
                    settings_row=settings_row,
                    project_id=project_id,
                    request=request,
                    reserved_cost=Decimal("0"),
                    reserved_tokens=reserved_tokens,
                    now=now,
                )
                if denial_reason is not None:
                    error = BudgetLimitExceededError(denial_reason)
                    self._append_denied_ledger(
                        session,
                        request,
                        model_id,
                        denial_reason,
                        receipt.pricing_evidence,
                        project_id=project_id,
                    )
                    return _TransactionOneOutcome(denial=error)

                reservation = LLMBudgetReservation(
                    request_id=request_id,
                    payload_hash=payload_hash,
                    project_id=project_id,
                    provider_name=receipt.provider_name,
                    requested_model_id=receipt.pinned_model_id,
                    request_category=request.request_category.value,
                    status="RESERVED",
                    reserved_cost_usd=Decimal("0.000000"),
                    reserved_tokens=reserved_tokens,
                    expires_at=now + timedelta(seconds=self._settings.worker_lease_seconds),
                    created_at=now,
                    updated_at=now,
                )
                session.add(reservation)
                session.flush()
                attempt = LLMRequestAttempt(
                    reservation_id=reservation.id,
                    attempt_number=1,
                    status="RESERVED",
                    created_at=now,
                )
                session.add(attempt)
                session.flush()
                return _TransactionOneOutcome(
                    reservation_id=reservation.id,
                    attempt_id=attempt.id,
                )
        except SQLAlchemyError as exc:
            logger.error(
                "llm_denied_db_unavailable request_id=%s event=transaction_one",
                request_id,
            )
            raise BudgetGuardUnavailableError(
                "Database reservation could not be completed."
            ) from exc

    def _budget_denial_reason(
        self,
        *,
        session: Session,
        settings_row: UserSettings,
        project_id: int | None,
        request: LLMExecutionRequest,
        reserved_cost: Decimal,
        reserved_tokens: int,
        now: datetime,
    ) -> str | None:
        day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        next_day = day_start + timedelta(days=1)
        month_start = day_start.replace(day=1)
        if month_start.month == 12:
            next_month = month_start.replace(year=month_start.year + 1, month=1)
        else:
            next_month = month_start.replace(month=month_start.month + 1)

        daily_request_limit = min(
            self._settings.max_llm_requests_per_day,
            settings_row.max_llm_requests_per_day,
        )
        minute_request_limit = min(
            self._settings.max_llm_requests_per_minute,
            settings_row.max_llm_requests_per_minute,
        )
        post_call_limit = min(
            self._settings.max_llm_calls_per_post,
            settings_row.max_llm_calls_per_post,
        )
        concurrency_limit = min(
            self._settings.max_llm_concurrent_requests,
            settings_row.max_llm_concurrent_requests,
        )

        daily_requests = self._attempt_count(
            session,
            start=day_start,
            end=next_day,
        )
        if daily_requests >= daily_request_limit:
            return "daily_request_limit"
        minute_requests = self._attempt_count(
            session,
            start=now - timedelta(seconds=60),
            end=now,
        )
        if minute_requests >= minute_request_limit:
            return "minute_request_limit"
        concurrent = session.scalar(
            select(func.count())
            .select_from(LLMBudgetReservation)
            .where(LLMBudgetReservation.status.in_(ACTIVE_RESERVATION_STATES))
        )
        if int(concurrent or 0) >= concurrency_limit:
            return "concurrency_limit"

        if project_id is not None:
            post_calls = session.scalar(
                select(func.count())
                .select_from(LLMBudgetReservation)
                .where(
                    LLMBudgetReservation.project_id == project_id,
                    LLMBudgetReservation.request_category
                    == "INITIAL_POST_PRODUCTION",
                    LLMBudgetReservation.status.in_(
                        ("RESERVED", "SETTLED", "NEEDS_RECONCILIATION")
                    ),
                )
            )
            if (
                request.request_category.value == "INITIAL_POST_PRODUCTION"
                and int(post_calls or 0) >= post_call_limit
            ):
                return "calls_per_post_limit"

            current_project_tokens = self._effective_project_tokens(
                session,
                project_id,
            )
            if (
                current_project_tokens + reserved_tokens
                > self._settings.max_tokens_per_project
            ):
                return "project_token_limit"

        daily_limit = min(
            self._settings.max_daily_usd,
            settings_row.max_daily_usd,
        )
        monthly_limit = min(
            self._settings.max_monthly_usd,
            settings_row.max_monthly_usd,
        )
        project_spend_limit = min(
            self._settings.max_estimated_usd_per_project,
            settings_row.max_project_usd,
        )
        daily_spend = self._effective_spend(
            session,
            start=day_start,
            end=next_day,
        )
        if daily_spend + reserved_cost > daily_limit:
            return "daily_spend_limit"
        monthly_spend = self._effective_spend(
            session,
            start=month_start,
            end=next_month,
        )
        if monthly_spend + reserved_cost > monthly_limit:
            return "monthly_spend_limit"
        if project_id is not None:
            project_spend = self._effective_spend(
                session,
                project_id=project_id,
            )
            if project_spend + reserved_cost > project_spend_limit:
                return "project_spend_limit"
        return None

    def _attempt_count(
        self,
        session: Session,
        *,
        start: datetime,
        end: datetime,
    ) -> int:
        count = session.scalar(
            select(func.count())
            .select_from(LLMRequestAttempt)
            .where(
                LLMRequestAttempt.created_at >= start,
                LLMRequestAttempt.created_at < end,
                LLMRequestAttempt.status.in_(COUNTED_ATTEMPT_STATES),
            )
        )
        return int(count or 0)

    def _effective_spend(
        self,
        session: Session,
        *,
        project_id: int | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> Decimal:
        adjustment_totals = (
            select(
                LLMLedgerAdjustment.reservation_id.label("reservation_id"),
                func.sum(LLMLedgerAdjustment.cost_delta_usd).label("cost_delta"),
            )
            .group_by(LLMLedgerAdjustment.reservation_id)
            .subquery()
        )
        settled = (
            select(
                func.coalesce(
                    func.sum(
                        func.coalesce(
                            LLMUsageLedger.actual_cost_usd,
                            Decimal("0"),
                        )
                        + func.coalesce(
                            adjustment_totals.c.cost_delta,
                            Decimal("0"),
                        )
                    ),
                    Decimal("0"),
                )
            )
            .select_from(LLMBudgetReservation)
            .join(
                LLMUsageLedger,
                LLMUsageLedger.reservation_id == LLMBudgetReservation.id,
            )
            .outerjoin(
                adjustment_totals,
                adjustment_totals.c.reservation_id == LLMBudgetReservation.id,
            )
            .where(LLMBudgetReservation.status == "SETTLED")
        )
        if project_id is not None:
            settled = settled.where(LLMBudgetReservation.project_id == project_id)
        if start is not None:
            settled = settled.where(LLMBudgetReservation.created_at >= start)
        if end is not None:
            settled = settled.where(LLMBudgetReservation.created_at < end)
        settled_cost = _as_decimal(session.scalar(settled))

        holds = (
            select(
                func.coalesce(
                    func.sum(LLMBudgetReservation.reserved_cost_usd),
                    Decimal("0"),
                )
            )
            .where(LLMBudgetReservation.status.in_(ACTIVE_RESERVATION_STATES))
        )
        if project_id is not None:
            holds = holds.where(LLMBudgetReservation.project_id == project_id)
        if start is not None:
            holds = holds.where(LLMBudgetReservation.created_at >= start)
        if end is not None:
            holds = holds.where(LLMBudgetReservation.created_at < end)
        return settled_cost + _as_decimal(session.scalar(holds))

    def _effective_project_tokens(
        self,
        session: Session,
        project_id: int,
    ) -> int:
        adjustment_totals = (
            select(
                LLMLedgerAdjustment.reservation_id.label("reservation_id"),
                func.sum(LLMLedgerAdjustment.token_delta).label("token_delta"),
            )
            .group_by(LLMLedgerAdjustment.reservation_id)
            .subquery()
        )
        settled = session.scalar(
            select(
                func.coalesce(
                    func.sum(
                        func.coalesce(LLMUsageLedger.total_tokens, 0)
                        + func.coalesce(adjustment_totals.c.token_delta, 0)
                    ),
                    0,
                )
            )
            .select_from(LLMBudgetReservation)
            .join(
                LLMUsageLedger,
                LLMUsageLedger.reservation_id == LLMBudgetReservation.id,
            )
            .outerjoin(
                adjustment_totals,
                adjustment_totals.c.reservation_id == LLMBudgetReservation.id,
            )
            .where(
                LLMBudgetReservation.status == "SETTLED",
                LLMBudgetReservation.project_id == project_id,
            )
        )
        held = session.scalar(
            select(func.coalesce(func.sum(LLMBudgetReservation.reserved_tokens), 0))
            .where(
                LLMBudgetReservation.status.in_(ACTIVE_RESERVATION_STATES),
                LLMBudgetReservation.project_id == project_id,
            )
        )
        return int(settled or 0) + int(held or 0)

    def _valid_project_id(
        self,
        session: Session,
        project_id: int | None,
    ) -> int | None:
        if project_id is None:
            return None
        exists = session.scalar(
            select(ContentProject.id).where(ContentProject.id == project_id)
        )
        return project_id if exists is not None else None

    def _append_denied_ledger(
        self,
        session: Session,
        request: LLMExecutionRequest,
        model_id: str,
        reason: str,
        pricing_evidence: PricingEvidence | None,
        *,
        project_id: int | None = None,
    ) -> None:
        valid_project_id = (
            project_id
            if project_id is not None
            else self._valid_project_id(session, request.project_id)
        )
        provider = self._providers.provider
        session.add(
            LLMUsageLedger(
                request_id=str(request.request_id),
                reservation_id=None,
                project_id=valid_project_id,
                provider_name=provider.provider_name,
                requested_model_id=(model_id or "unknown")[:160],
                actual_model_id=None,
                request_category=request.request_category.value,
                decision="DENIED",
                outcome_status="REJECTED_BEFORE_RESERVATION",
                input_tokens=None,
                output_tokens=None,
                cached_tokens=None,
                total_tokens=None,
                estimated_cost_usd=Decimal("0.000000"),
                actual_cost_usd=None,
                cost_status=CostStatus.UNKNOWN.value,
                pricing_evidence=_pricing_evidence_dict(pricing_evidence),
                raw_usage_evidence={},
                retry_count=0,
                failure_reason=_safe_reason(reason),
                recorded_at=utcnow(),
            )
        )

    def _record_denial(
        self,
        request: LLMExecutionRequest,
        model_id: str,
        error: Exception,
        pricing_evidence: PricingEvidence | None,
    ) -> None:
        try:
            with self._session_factory() as session, session.begin():
                if isinstance(error, ProviderRateLimitError):
                    lock = session.scalar(
                        select(LLMBudgetLock)
                        .where(LLMBudgetLock.lock_key == "global_llm")
                        .with_for_update()
                    )
                    if lock is not None:
                        retry_after = _bounded_cooldown_seconds(
                            error.retry_after_seconds
                        )
                        lock.cooldown_until = utcnow() + timedelta(
                            seconds=retry_after
                        )
                        lock.updated_at = utcnow()
                self._append_denied_ledger(
                    session,
                    request,
                    model_id,
                    type(error).__name__,
                    pricing_evidence,
                )
        except SQLAlchemyError:
            logger.warning(
                "llm_denied_db_unavailable request_id=%s event=denial_ledger",
                request.request_id,
            )

    def _sweep_expired_reservations(
        self,
        session: Session,
        lock: LLMBudgetLock,
        now: datetime,
    ) -> None:
        expired = list(
            session.scalars(
                select(LLMBudgetReservation)
                .where(
                    LLMBudgetReservation.status == "RESERVED",
                    LLMBudgetReservation.expires_at <= now,
                )
                .with_for_update()
            )
        )
        if not expired:
            return
        for reservation in expired:
            attempt = session.scalar(
                select(LLMRequestAttempt)
                .where(
                    LLMRequestAttempt.reservation_id == reservation.id,
                    LLMRequestAttempt.status.in_(
                        ("RESERVED", "SUBMITTED_TO_PROVIDER")
                    ),
                )
                .order_by(LLMRequestAttempt.attempt_number.desc())
                .limit(1)
                .with_for_update()
            )
            if attempt is not None:
                attempt.status = "RECOVERED_EXPIRED"
                attempt.completed_at = now
                attempt.normalized_error_code = "reservation_lease_expired"
            reservation.status = "NEEDS_RECONCILIATION"
            reservation.reconciliation_reason = "reservation_lease_expired"
            reservation.updated_at = now
            existing_ledger = session.scalar(
                select(LLMUsageLedger.id).where(
                    LLMUsageLedger.reservation_id == reservation.id
                )
            )
            if existing_ledger is None:
                session.add(
                    LLMUsageLedger(
                        request_id=reservation.request_id,
                        reservation_id=reservation.id,
                        project_id=reservation.project_id,
                        provider_name=reservation.provider_name,
                        requested_model_id=reservation.requested_model_id,
                        actual_model_id=None,
                        request_category=reservation.request_category,
                        decision="PERMITTED",
                        outcome_status="NEEDS_RECONCILIATION",
                        input_tokens=None,
                        output_tokens=None,
                        cached_tokens=None,
                        total_tokens=None,
                        estimated_cost_usd=reservation.reserved_cost_usd,
                        actual_cost_usd=None,
                        cost_status=CostStatus.UNKNOWN.value,
                        pricing_evidence={},
                        raw_usage_evidence={},
                        retry_count=self._retry_count(session, reservation.id),
                        failure_reason="reservation_lease_expired",
                        recorded_at=now,
                    )
                )
        lock.circuit_broken_at = now
        lock.circuit_broken_reason = "expired_reservation_requires_reconciliation"
        lock.updated_at = now

    def _mark_submitted(
        self,
        reservation_id: int,
        attempt_id: int,
        *,
        remaining_deadline_seconds: float,
    ) -> None:
        if remaining_deadline_seconds <= 0:
            raise BudgetGuardError("Request deadline elapsed before dispatch.")

        denial: BudgetGuardError | None = None
        try:
            with self._session_factory() as session, session.begin():
                lock = session.scalar(
                    select(LLMBudgetLock)
                    .where(LLMBudgetLock.lock_key == "global_llm")
                    .with_for_update()
                )
                if lock is None:
                    denial = BudgetGuardUnavailableError(
                        "Global LLM budget lock is missing."
                    )
                else:
                    now = utcnow()
                    self._sweep_expired_reservations(session, lock, now)
                    if lock.circuit_broken_at is not None:
                        denial = CircuitBreakerOpenError(
                            "LLM circuit breaker is open pending reconciliation."
                        )
                    elif (
                        lock.cooldown_until is not None
                        and _as_utc(lock.cooldown_until) > now
                    ):
                        denial = ProviderCooldownError(
                            "Provider cooldown is active."
                        )
                    else:
                        reservation = session.scalar(
                            select(LLMBudgetReservation)
                            .where(LLMBudgetReservation.id == reservation_id)
                            .with_for_update()
                        )
                        attempt = session.scalar(
                            select(LLMRequestAttempt)
                            .where(LLMRequestAttempt.id == attempt_id)
                            .with_for_update()
                        )
                        if reservation is None or attempt is None:
                            denial = BudgetGuardUnavailableError(
                                "Reservation or attempt is unavailable for dispatch."
                            )
                        elif (
                            reservation.status != "RESERVED"
                            or _as_utc(reservation.expires_at) <= now
                        ):
                            denial = BudgetGuardUnavailableError(
                                "Reservation is not active for dispatch."
                            )
                        elif (
                            attempt.reservation_id != reservation.id
                            or attempt.status != "RESERVED"
                        ):
                            denial = BudgetGuardUnavailableError(
                                "Attempt is not authorized for this reservation."
                            )
                        else:
                            lease_window = max(
                                self._settings.worker_lease_seconds,
                                math.ceil(remaining_deadline_seconds)
                                + RESERVATION_LEASE_MARGIN_SECONDS,
                            )
                            reservation.expires_at = now + timedelta(
                                seconds=lease_window
                            )
                            reservation.updated_at = now
                            attempt.status = "SUBMITTED_TO_PROVIDER"
                            attempt.submitted_to_provider_at = now
        except SQLAlchemyError as exc:
            raise BudgetGuardUnavailableError(
                "Attempt dispatch state could not be persisted."
            ) from exc
        if denial is not None:
            raise denial

    def _mark_pre_send_failure(self, attempt_id: int, reason: str) -> None:
        try:
            with self._session_factory() as session, session.begin():
                attempt = session.get(LLMRequestAttempt, attempt_id)
                if attempt is None:
                    raise BudgetGuardUnavailableError(
                        "Attempt disappeared before pre-send failure was recorded."
                    )
                attempt.status = "FAILED_BEFORE_SUBMISSION"
                attempt.submitted_to_provider_at = None
                attempt.completed_at = utcnow()
                attempt.normalized_error_code = reason
        except SQLAlchemyError as exc:
            raise BudgetGuardUnavailableError(
                "Pre-send failure could not be persisted."
            ) from exc

    def _create_retry_attempt(
        self,
        reservation_id: int,
        attempt_number: int,
        *,
        remaining_deadline_seconds: float,
    ) -> int | None:
        if remaining_deadline_seconds <= 0:
            return None

        try:
            with self._session_factory() as session, session.begin():
                lock = session.scalar(
                    select(LLMBudgetLock)
                    .where(LLMBudgetLock.lock_key == "global_llm")
                    .with_for_update()
                )
                if lock is None:
                    return None
                now = utcnow()
                self._sweep_expired_reservations(session, lock, now)
                if lock.circuit_broken_at is not None or (
                    lock.cooldown_until is not None
                    and _as_utc(lock.cooldown_until) > now
                ):
                    return None
                reservation = session.scalar(
                    select(LLMBudgetReservation)
                    .where(LLMBudgetReservation.id == reservation_id)
                    .with_for_update()
                )
                if (
                    reservation is None
                    or reservation.status != "RESERVED"
                    or _as_utc(reservation.expires_at) <= now
                    or lock.circuit_broken_at is not None
                    or (
                        lock.cooldown_until is not None
                        and _as_utc(lock.cooldown_until) > now
                    )
                ):
                    return None
                settings_row = session.get(UserSettings, 1)
                if settings_row is None:
                    return None
                day_start = now.replace(
                    hour=0,
                    minute=0,
                    second=0,
                    microsecond=0,
                )
                if self._attempt_count(
                    session,
                    start=day_start,
                    end=day_start + timedelta(days=1),
                ) >= min(
                    self._settings.max_llm_requests_per_day,
                    settings_row.max_llm_requests_per_day,
                ):
                    return None
                if self._attempt_count(
                    session,
                    start=now - timedelta(seconds=60),
                    end=now,
                ) >= min(
                    self._settings.max_llm_requests_per_minute,
                    settings_row.max_llm_requests_per_minute,
                ):
                    return None
                lease_window = max(
                    self._settings.worker_lease_seconds,
                    math.ceil(remaining_deadline_seconds)
                    + RESERVATION_LEASE_MARGIN_SECONDS,
                )
                reservation.expires_at = now + timedelta(seconds=lease_window)
                reservation.updated_at = now
                attempt = LLMRequestAttempt(
                    reservation_id=reservation_id,
                    attempt_number=attempt_number,
                    status="RESERVED",
                    created_at=now,
                )
                session.add(attempt)
                session.flush()
                return attempt.id
        except SQLAlchemyError as exc:
            raise BudgetGuardUnavailableError(
                "Retry accounting could not be persisted."
            ) from exc

    def _finish_pre_dispatch_failure(
        self,
        *,
        request: LLMExecutionRequest,
        receipt: FreeEligibilityReceipt,
        reservation_id: int,
        attempt_id: int,
        reason: str,
        retry_count: int,
    ) -> None:
        def finish(session: Session, now: datetime) -> None:
            reservation = session.scalar(
                select(LLMBudgetReservation)
                .where(LLMBudgetReservation.id == reservation_id)
                .with_for_update()
            )
            attempt = session.get(LLMRequestAttempt, attempt_id)
            if reservation is None or attempt is None:
                raise BudgetGuardUnavailableError(
                    "Reservation disappeared before pre-dispatch release."
                )
            if reservation.status != "RESERVED":
                return
            attempt.status = "FAILED_BEFORE_SUBMISSION"
            attempt.submitted_to_provider_at = None
            attempt.completed_at = now
            attempt.normalized_error_code = _safe_reason(reason)
            reservation.status = "RELEASED"
            reservation.reserved_cost_usd = Decimal("0.000000")
            reservation.reserved_tokens = 0
            reservation.reconciliation_reason = None
            reservation.updated_at = now
            session.add(
                LLMUsageLedger(
                    request_id=reservation.request_id,
                    reservation_id=reservation.id,
                    project_id=reservation.project_id,
                    provider_name=reservation.provider_name,
                    requested_model_id=reservation.requested_model_id,
                    actual_model_id=None,
                    request_category=reservation.request_category,
                    decision="PERMITTED",
                    outcome_status="RELEASED_PRE_DISPATCH",
                    input_tokens=0,
                    output_tokens=0,
                    cached_tokens=0,
                    total_tokens=0,
                    estimated_cost_usd=Decimal("0.000000"),
                    actual_cost_usd=Decimal("0.000000"),
                    cost_status=CostStatus.VERIFIED_ZERO.value,
                    pricing_evidence=_pricing_evidence_dict(
                        receipt.pricing_evidence
                    ),
                    raw_usage_evidence={},
                    retry_count=retry_count,
                    failure_reason=_safe_reason(reason),
                    recorded_at=now,
                )
            )

        self._run_accounting_transaction(
            finish,
            request_id=str(request.request_id),
            reservation_id=reservation_id,
            requested_model_id=receipt.pinned_model_id,
        )

    def _finish_ambiguous_failure(
        self,
        *,
        request: LLMExecutionRequest,
        receipt: FreeEligibilityReceipt,
        reservation_id: int,
        attempt_id: int,
        attempt_number: int,
        reason: str,
        provider_error: ProviderError,
    ) -> None:
        def finish(session: Session, now: datetime) -> None:
            lock = session.scalar(
                select(LLMBudgetLock)
                .where(LLMBudgetLock.lock_key == "global_llm")
                .with_for_update()
            )
            reservation = session.scalar(
                select(LLMBudgetReservation)
                .where(LLMBudgetReservation.id == reservation_id)
                .with_for_update()
            )
            attempt = session.get(LLMRequestAttempt, attempt_id)
            if reservation is None or attempt is None or lock is None:
                raise BudgetGuardUnavailableError(
                    "Reservation state is unavailable after provider dispatch."
                )
            if reservation.status != "RESERVED":
                return
            attempt.status = "UNKNOWN_EXECUTION_OUTCOME"
            attempt.completed_at = now
            attempt.http_status = provider_error.status_code
            attempt.normalized_error_code = _safe_reason(reason)
            reservation.status = "NEEDS_RECONCILIATION"
            reservation.reconciliation_reason = _safe_reason(reason)
            reservation.updated_at = now
            lock.circuit_broken_at = now
            lock.circuit_broken_reason = _safe_reason(reason)
            if (
                isinstance(provider_error, ProviderRateLimitError)
                or (
                    isinstance(provider_error, ProviderServerError)
                    and provider_error.status_code == 503
                )
            ):
                cooldown = _bounded_cooldown_seconds(
                    provider_error.retry_after_seconds
                )
                lock.cooldown_until = now + timedelta(
                    seconds=cooldown
                )
            lock.updated_at = now
            session.add(
                LLMUsageLedger(
                    request_id=reservation.request_id,
                    reservation_id=reservation.id,
                    project_id=reservation.project_id,
                    provider_name=reservation.provider_name,
                    requested_model_id=reservation.requested_model_id,
                    actual_model_id=None,
                    request_category=reservation.request_category,
                    decision="PERMITTED",
                    outcome_status="NEEDS_RECONCILIATION",
                    input_tokens=None,
                    output_tokens=None,
                    cached_tokens=None,
                    total_tokens=None,
                    estimated_cost_usd=reservation.reserved_cost_usd,
                    actual_cost_usd=None,
                    cost_status=CostStatus.UNKNOWN.value,
                    pricing_evidence=_pricing_evidence_dict(
                        receipt.pricing_evidence
                    ),
                    raw_usage_evidence={},
                    retry_count=attempt_number - 1,
                    failure_reason=_safe_reason(reason),
                    recorded_at=now,
                )
            )

        self._run_accounting_transaction(
            finish,
            request_id=str(request.request_id),
            reservation_id=reservation_id,
            requested_model_id=receipt.pinned_model_id,
        )

    def _finish_provider_rejection(
        self,
        *,
        request: LLMExecutionRequest,
        receipt: FreeEligibilityReceipt,
        reservation_id: int,
        attempt_id: int,
        attempt_number: int,
        provider_error: ProviderError,
    ) -> None:
        reason = self._provider_error_code(provider_error)

        def finish(session: Session, now: datetime) -> None:
            lock = session.scalar(
                select(LLMBudgetLock)
                .where(LLMBudgetLock.lock_key == "global_llm")
                .with_for_update()
            )
            reservation = session.scalar(
                select(LLMBudgetReservation)
                .where(LLMBudgetReservation.id == reservation_id)
                .with_for_update()
            )
            attempt = session.get(LLMRequestAttempt, attempt_id)
            if reservation is None or attempt is None or lock is None:
                raise BudgetGuardUnavailableError(
                    "Reservation state is unavailable after provider rejection."
                )
            if reservation.status != "RESERVED":
                return

            estimated_cost = reservation.reserved_cost_usd
            attempt.status = "REJECTED_BY_PROVIDER"
            attempt.completed_at = now
            attempt.http_status = provider_error.status_code
            attempt.normalized_error_code = _safe_reason(reason)
            reservation.status = "RELEASED"
            reservation.reserved_cost_usd = Decimal("0.000000")
            reservation.reserved_tokens = 0
            reservation.reconciliation_reason = None
            reservation.updated_at = now

            if isinstance(provider_error, ProviderRateLimitError):
                cooldown_until = now + timedelta(
                    seconds=_bounded_cooldown_seconds(
                        provider_error.retry_after_seconds
                    )
                )
                if (
                    lock.cooldown_until is None
                    or _as_utc(lock.cooldown_until) < cooldown_until
                ):
                    lock.cooldown_until = cooldown_until
                lock.updated_at = now

            session.add(
                LLMUsageLedger(
                    request_id=reservation.request_id,
                    reservation_id=reservation.id,
                    project_id=reservation.project_id,
                    provider_name=reservation.provider_name,
                    requested_model_id=reservation.requested_model_id,
                    actual_model_id=None,
                    request_category=reservation.request_category,
                    decision="PERMITTED",
                    outcome_status="PROVIDER_REJECTED",
                    input_tokens=None,
                    output_tokens=None,
                    cached_tokens=None,
                    total_tokens=None,
                    estimated_cost_usd=estimated_cost,
                    actual_cost_usd=None,
                    cost_status=CostStatus.UNKNOWN.value,
                    pricing_evidence=_pricing_evidence_dict(
                        receipt.pricing_evidence
                    ),
                    raw_usage_evidence={},
                    retry_count=attempt_number - 1,
                    failure_reason=_safe_reason(reason),
                    recorded_at=now,
                )
            )

        self._run_accounting_transaction(
            finish,
            request_id=str(request.request_id),
            reservation_id=reservation_id,
            requested_model_id=receipt.pinned_model_id,
        )

    def _finish_result(
        self,
        *,
        request: LLMExecutionRequest,
        receipt: FreeEligibilityReceipt,
        reservation_id: int,
        attempt_id: int,
        attempt_number: int,
        result: ProviderExecutionResult,
        settled: bool,
        reason: str | None,
    ) -> None:
        def finish(session: Session, now: datetime) -> None:
            lock = session.scalar(
                select(LLMBudgetLock)
                .where(LLMBudgetLock.lock_key == "global_llm")
                .with_for_update()
            )
            reservation = session.scalar(
                select(LLMBudgetReservation)
                .where(LLMBudgetReservation.id == reservation_id)
                .with_for_update()
            )
            attempt = session.get(LLMRequestAttempt, attempt_id)
            if reservation is None or attempt is None or lock is None:
                raise BudgetGuardUnavailableError(
                    "Reservation state is unavailable after provider response."
                )
            if reservation.status != "RESERVED":
                return

            usage = result.usage
            cost_status = usage.cost_status
            actual_cost = usage.reported_cost_usd
            estimated_cost = reservation.reserved_cost_usd
            final_reason = reason
            if actual_cost is not None and _cost_exceeds_storage(actual_cost):
                actual_cost = None
                cost_status = CostStatus.UNEXPECTED_CHARGE
                final_reason = "reported_cost_precision_exceeds_ledger"
            if not settled and cost_status is not CostStatus.UNEXPECTED_CHARGE:
                cost_status = CostStatus.UNKNOWN
            if (
                not settled
                and cost_status is CostStatus.UNEXPECTED_CHARGE
                and actual_cost is not None
                and actual_cost > reservation.reserved_cost_usd
            ):
                reservation.reserved_cost_usd = actual_cost
            if not settled:
                reservation.status = "NEEDS_RECONCILIATION"
                reservation.reconciliation_reason = _safe_reason(
                    final_reason or "provider_result_anomaly"
                )
                lock.circuit_broken_at = now
                lock.circuit_broken_reason = reservation.reconciliation_reason
                attempt.status = "SUCCEEDED"
            else:
                reservation.status = "SETTLED"
                reservation.reserved_cost_usd = Decimal("0.000000")
                reservation.reserved_tokens = 0
                reservation.reconciliation_reason = None
                attempt.status = "SUCCEEDED"
            attempt.completed_at = now
            attempt.http_status = result.http_status
            attempt.latency_ms = max(0, result.latency_ms)
            attempt.normalized_error_code = (
                None
                if settled
                else _safe_reason(final_reason or "provider_result_anomaly")
            )
            reservation.updated_at = now
            lock.updated_at = now

            session.add(
                LLMUsageLedger(
                    request_id=reservation.request_id,
                    reservation_id=reservation.id,
                    project_id=reservation.project_id,
                    provider_name=reservation.provider_name,
                    requested_model_id=reservation.requested_model_id,
                    actual_model_id=result.returned_model_id,
                    request_category=reservation.request_category,
                    decision="PERMITTED",
                    outcome_status="SETTLED" if settled else "NEEDS_RECONCILIATION",
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    cached_tokens=usage.cached_tokens,
                    total_tokens=usage.total_tokens,
                    estimated_cost_usd=estimated_cost,
                    actual_cost_usd=actual_cost,
                    cost_status=cost_status.value,
                    pricing_evidence=_pricing_evidence_dict(
                        result.pricing_evidence
                    ),
                    raw_usage_evidence=_json_safe(
                        dict(usage.raw_usage_evidence)
                    ),
                    retry_count=attempt_number - 1,
                    failure_reason=(
                        None
                        if settled
                        else _safe_reason(final_reason or "provider_result_anomaly")
                    ),
                    recorded_at=now,
                )
            )

        self._run_accounting_transaction(
            finish,
            request_id=str(request.request_id),
            reservation_id=reservation_id,
            requested_model_id=receipt.pinned_model_id,
            result=result,
        )

    def _run_accounting_transaction(
        self,
        operation: Callable[[Session, datetime], None],
        *,
        request_id: str,
        reservation_id: int,
        requested_model_id: str,
        result: ProviderExecutionResult | None = None,
    ) -> None:
        for retry_index, delay in enumerate((0.0, *POST_DISPATCH_DB_RETRIES)):
            if delay:
                self._sleep(delay)
            try:
                with self._session_factory() as session, session.begin():
                    existing = session.scalar(
                        select(LLMUsageLedger.id).where(
                            LLMUsageLedger.reservation_id == reservation_id
                        )
                    )
                    if existing is not None:
                        return
                    operation(session, utcnow())
                return
            except SQLAlchemyError:
                if retry_index < len(POST_DISPATCH_DB_RETRIES):
                    continue
        usage = result.usage if result is not None else None
        logger.critical(
            "llm_accounting_persistence_failed request_id=%s "
            "reservation_id=%s model_id=%s returned_model_id=%s "
            "input_tokens=%s output_tokens=%s total_tokens=%s "
            "reported_cost=%s",
            request_id,
            reservation_id,
            requested_model_id,
            result.returned_model_id if result is not None else None,
            usage.input_tokens if usage is not None else None,
            usage.output_tokens if usage is not None else None,
            usage.total_tokens if usage is not None else None,
            usage.reported_cost_usd if usage is not None else None,
        )
        raise BudgetGuardUnavailableError(
            "Accounting state could not be persisted; reconciliation may be required."
        )

    def _is_verified_zero(
        self,
        result: ProviderExecutionResult,
        receipt: FreeEligibilityReceipt,
    ) -> bool:
        usage = result.usage
        return (
            not result.model_mismatch
            and result.returned_model_id == receipt.pinned_model_id
            and result.requested_model_id == receipt.pinned_model_id
            and usage.cost_status is CostStatus.VERIFIED_ZERO
            and usage.reported_cost_usd == Decimal("0")
            and usage.input_tokens is not None
            and usage.output_tokens is not None
            and usage.total_tokens is not None
            and usage.total_tokens
            >= usage.input_tokens + usage.output_tokens
            and (
                usage.cached_tokens is None
                or 0 <= usage.cached_tokens <= usage.input_tokens
            )
        )

    @staticmethod
    def _result_anomaly(result: ProviderExecutionResult) -> str:
        if result.model_mismatch or result.returned_model_id != result.requested_model_id:
            return "model_mismatch"
        if result.usage.cost_status is CostStatus.UNEXPECTED_CHARGE:
            return "unexpected_nonzero_cost"
        if result.usage.usage_anomaly_reason:
            return result.usage.usage_anomaly_reason
        return "provider_result_integrity_failure"

    def _retry_count(self, session: Session, reservation_id: int) -> int:
        attempts = session.scalar(
            select(func.count())
            .select_from(LLMRequestAttempt)
            .where(
                LLMRequestAttempt.reservation_id == reservation_id,
                LLMRequestAttempt.attempt_number > 1,
            )
        )
        return int(attempts or 0)

    def _payload_hash(self, request: LLMExecutionRequest) -> str:
        payload = json.dumps(
            request.normalized_payload(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _replay_result(
        self,
        reservation: LLMBudgetReservation,
        ledger: LLMUsageLedger,
    ) -> IdempotentReplayResult:
        return IdempotentReplayResult(
            request_id=UUID(reservation.request_id),
            status=reservation.status,
            provider_name=reservation.provider_name,
            requested_model_id=reservation.requested_model_id,
            actual_model_id=ledger.actual_model_id,
            input_tokens=ledger.input_tokens,
            output_tokens=ledger.output_tokens,
            total_tokens=ledger.total_tokens,
            cost_status=CostStatus(ledger.cost_status),
        )

    @staticmethod
    def _provider_error_code(error: ProviderError) -> str:
        if isinstance(error, ProviderInsufficientCreditsError):
            return "provider_insufficient_credits"
        if isinstance(error, ProviderRateLimitError):
            return "provider_rate_limited"
        if error.status_code is not None:
            return f"provider_http_{error.status_code}"
        return type(error).__name__.lower()

    def _record_startup_diagnostics(self) -> None:
        self.startup_check()

    def _create_retry_attempt_for_test(
        self,
        reservation_id: int,
        attempt_number: int,
        remaining_deadline_seconds: float,
    ) -> int | None:
        return self._create_retry_attempt(
            reservation_id,
            attempt_number,
            remaining_deadline_seconds=remaining_deadline_seconds,
        )


class LLMGateway:
    def __init__(self, budget_guard: BudgetGuard) -> None:
        self._guard = budget_guard

    def complete(
        self,
        request: LLMExecutionRequest,
        cancel_event: Event | None = None,
    ) -> ProviderExecutionResult | IdempotentReplayResult:
        return self._guard.execute_guarded(request, cancel_event=cancel_event)

    def close(self) -> None:
        self._guard.close()


def get_llm_gateway(request: Request) -> LLMGateway:
    return request.app.state.llm_gateway


def estimate_input_tokens(request: LLMExecutionRequest) -> int:
    # Byte-level tokenizers can fall back to one token per UTF-8 byte; the
    # per-message and conversation margins cover ordinary chat framing.
    return 32 + sum(
        32
        + len(message.role.encode("utf-8"))
        + len(message.content.encode("utf-8"))
        for message in request.messages
    )


def bootstrap_singleton_settings(
    session_factory: sessionmaker[Session],
) -> bool:
    created = False
    try:
        with session_factory() as session, session.begin():
            lock = session.scalar(
                select(LLMBudgetLock)
                .where(LLMBudgetLock.lock_key == "global_llm")
                .with_for_update()
            )
            if lock is None:
                raise BudgetGuardUnavailableError(
                    "Run Alembic upgrade to create the global LLM lock first."
                )
            row = session.get(UserSettings, 1)
            if row is None:
                session.add(UserSettings(id=1))
                created = True
    except SQLAlchemyError as exc:
        raise BudgetGuardUnavailableError(
            "Could not initialize singleton user settings."
        ) from exc
    return created


def reconcile_reservation(
    session_factory: sessionmaker[Session],
    *,
    reservation_id: int,
    operator_id: str,
    resolution_action: str,
    cost_delta_usd: Decimal,
    resolved_cost_status: CostStatus,
    token_delta: int,
    reason: str,
) -> None:
    if not operator_id.strip() or len(operator_id) > 120:
        raise ReconciliationError("operator_id must contain 1 to 120 characters.")
    if not reason.strip():
        raise ReconciliationError("A reconciliation reason is required.")
    if resolution_action not in {"CONFIRM_SETTLED", "CONFIRM_RELEASED"}:
        raise ReconciliationError("Unsupported reconciliation action.")
    if resolved_cost_status not in {
        CostStatus.VERIFIED_ZERO,
        CostStatus.ESTIMATED,
        CostStatus.UNEXPECTED_CHARGE,
    }:
        raise ReconciliationError("Unsupported resolved cost status.")
    if not cost_delta_usd.is_finite() or _cost_exceeds_storage(cost_delta_usd):
        raise ReconciliationError("Cost adjustment exceeds supported precision.")
    if token_delta < -2_147_483_648 or token_delta > 2_147_483_647:
        raise ReconciliationError("Token adjustment is outside database bounds.")
    if resolution_action == "CONFIRM_RELEASED" and (
        resolved_cost_status is not CostStatus.VERIFIED_ZERO
        or cost_delta_usd != Decimal("0")
        or token_delta != 0
    ):
        raise ReconciliationError(
            "A release requires verified zero cost and zero token usage."
        )

    now = utcnow()
    try:
        with session_factory() as session, session.begin():
            lock = session.scalar(
                select(LLMBudgetLock)
                .where(LLMBudgetLock.lock_key == "global_llm")
                .with_for_update()
            )
            reservation = session.scalar(
                select(LLMBudgetReservation)
                .where(LLMBudgetReservation.id == reservation_id)
                .with_for_update()
            )
            if lock is None or reservation is None:
                raise ReconciliationError("Reservation or global lock was not found.")
            if reservation.status != "NEEDS_RECONCILIATION":
                raise ReconciliationError(
                    "Only unresolved reservations may be reconciled."
                )
            ledger = session.scalar(
                select(LLMUsageLedger).where(
                    LLMUsageLedger.reservation_id == reservation_id
                )
            )
            if ledger is None:
                raise ReconciliationError(
                    "The unresolved reservation has no immutable ledger entry."
                )
            effective_cost = (
                ledger.actual_cost_usd or Decimal("0")
            ) + cost_delta_usd
            if effective_cost < 0:
                raise ReconciliationError(
                    "Reconciliation cannot produce a negative audited cost."
                )
            effective_tokens = (ledger.total_tokens or 0) + token_delta
            if effective_tokens < 0:
                raise ReconciliationError(
                    "Reconciliation cannot produce negative token usage."
                )
            if (
                resolved_cost_status is CostStatus.VERIFIED_ZERO
                and effective_cost != 0
            ):
                raise ReconciliationError(
                    "Verified-zero reconciliation must result in zero cost."
                )
            if resolution_action == "CONFIRM_RELEASED" and (
                effective_cost != 0 or effective_tokens != 0
            ):
                raise ReconciliationError(
                    "A released reservation must reconcile to zero cost and tokens."
                )
            session.add(
                LLMLedgerAdjustment(
                    ledger_id=ledger.id,
                    reservation_id=reservation.id,
                    operator_id=operator_id.strip(),
                    resolution_action=resolution_action,
                    cost_delta_usd=cost_delta_usd,
                    resolved_cost_status=resolved_cost_status.value,
                    token_delta=token_delta,
                    reason=reason.strip(),
                    created_at=now,
                )
            )
            reservation.status = (
                "SETTLED" if resolution_action == "CONFIRM_SETTLED" else "RELEASED"
            )
            reservation.reserved_cost_usd = Decimal("0.000000")
            reservation.reserved_tokens = 0
            reservation.reconciliation_reason = None
            reservation.updated_at = now
            unresolved_count = session.scalar(
                select(func.count())
                .select_from(LLMBudgetReservation)
                .where(
                    LLMBudgetReservation.status == "NEEDS_RECONCILIATION",
                    LLMBudgetReservation.id != reservation_id,
                )
            )
            if int(unresolved_count or 0) == 0:
                lock.circuit_broken_at = None
                lock.circuit_broken_reason = None
            lock.updated_at = now
    except SQLAlchemyError as exc:
        raise BudgetGuardUnavailableError(
            "Reconciliation transaction could not be completed."
        ) from exc


def _pricing_evidence_dict(
    evidence: PricingEvidence | None,
) -> dict[str, object]:
    if evidence is None:
        return {}
    return {
        "source": evidence.source,
        "verified_at_utc": evidence.verified_at_utc.isoformat(),
        "expires_at_utc": evidence.expires_at_utc.isoformat(),
        "requested_model_id": evidence.requested_model_id,
        "verified_provider_slugs": list(evidence.verified_provider_slugs),
        "all_eligible_endpoints_zero": evidence.all_eligible_endpoints_zero,
        "effective_context_tokens": evidence.effective_context_tokens,
        "effective_max_completion_tokens": evidence.effective_max_completion_tokens,
        "endpoints_checked": [
            {
                "provider_slug": endpoint.provider_slug,
                "endpoint_slug": endpoint.endpoint_slug,
                "endpoint_label": endpoint.endpoint_label,
                "context_length": endpoint.context_length,
                "max_completion_tokens": endpoint.max_completion_tokens,
                "pricing_fields": dict(endpoint.pricing_fields),
                "all_fields_zero": endpoint.all_fields_zero,
            }
            for endpoint in evidence.endpoints_checked
        ],
    }


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _as_decimal(value: object) -> Decimal:
    if isinstance(value, Decimal):
        return value
    if value is None:
        return Decimal("0")
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise BudgetGuardUnavailableError(
            "Database returned an invalid decimal accounting value."
        ) from exc


def _json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, CostStatus):
        return value.value
    return value


def _safe_reason(value: str) -> str:
    safe = "".join(
        character
        for character in value
        if character.isalnum() or character in {"_", "-", "."}
    )
    return safe[:240] or "unknown_failure"


def _bounded_cooldown_seconds(retry_after: float | None) -> float:
    if retry_after is None or not math.isfinite(retry_after):
        return 300.0
    return min(max(retry_after, 1.0), 3600.0)


def _cost_exceeds_storage(value: Decimal) -> bool:
    if abs(value) >= Decimal("1000000"):
        return True
    try:
        return value != value.quantize(Decimal("0.000001"))
    except InvalidOperation:
        return True


def _cli() -> int:
    parser = argparse.ArgumentParser(description="Phase 3 LLM billing maintenance.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("bootstrap", help="Create users_settings(id=1) if absent.")
    reconcile_parser = subparsers.add_parser(
        "reconcile",
        help="Append an operator adjustment for an unresolved reservation.",
    )
    reconcile_parser.add_argument("--reservation-id", type=int, required=True)
    reconcile_parser.add_argument("--operator-id", required=True)
    reconcile_parser.add_argument(
        "--action",
        choices=("CONFIRM_SETTLED", "CONFIRM_RELEASED"),
        required=True,
    )
    reconcile_parser.add_argument("--cost-delta-usd", default="0")
    reconcile_parser.add_argument(
        "--cost-status",
        choices=tuple(
            status.value
            for status in (
                CostStatus.VERIFIED_ZERO,
                CostStatus.ESTIMATED,
                CostStatus.UNEXPECTED_CHARGE,
            )
        ),
        required=True,
    )
    reconcile_parser.add_argument("--token-delta", type=int, default=0)
    reconcile_parser.add_argument("--reason", required=True)
    arguments = parser.parse_args()

    from app.db.session import build_engine, build_session_factory

    settings = get_settings()
    configure_logging(settings)
    engine = build_engine(settings.database_url.get_secret_value())
    try:
        factory = build_session_factory(engine)
        if arguments.command == "bootstrap":
            created = bootstrap_singleton_settings(factory)
            print("Created users_settings(id=1)." if created else "Settings row already exists.")
            return 0
        try:
            cost_delta = Decimal(arguments.cost_delta_usd)
        except InvalidOperation as exc:
            parser.error("--cost-delta-usd must be a finite decimal.")
            raise exc
        reconcile_reservation(
            factory,
            reservation_id=arguments.reservation_id,
            operator_id=arguments.operator_id,
            resolution_action=arguments.action,
            cost_delta_usd=cost_delta,
            resolved_cost_status=CostStatus(arguments.cost_status),
            token_delta=arguments.token_delta,
            reason=arguments.reason,
        )
        print(f"Reconciled reservation {arguments.reservation_id}.")
        return 0
    finally:
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(_cli())
