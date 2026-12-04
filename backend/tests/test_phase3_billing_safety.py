from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from decimal import Decimal
from uuid import uuid4

from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config as AlembicConfig
from alembic.migration import MigrationContext
import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError
from sqlalchemy import inspect, select, update
from sqlalchemy.exc import SQLAlchemyError

from app.config import Settings
from app.db.models import (
    Base,
    Campaign,
    ContentProject,
    LLMBudgetLock,
    LLMBudgetReservation,
    LLMLedgerAdjustment,
    LLMRequestAttempt,
    LLMUsageLedger,
    UserSettings,
    utcnow,
)
from app.db.session import build_engine, build_session_factory
from app.main import create_app
from app.providers.llm.base import (
    BillingDeniedError,
    ChatMessage,
    CostStatus,
    IdempotentReplayResult,
    LLMExecutionRequest,
    ProviderAuthError,
    ProviderBadRequestError,
    ProviderExecutionResult,
    ProviderInsufficientCreditsError,
    ProviderInvalidResponseError,
    ProviderRateLimitError,
    ProviderServerError,
    ProviderTimeoutError,
    ProviderUsageMetadata,
    RequestCategory,
)
from app.providers.llm.mock import MockLLMProvider
from app.providers.llm.openrouter import OpenRouterFreeAdapter
from app.services.budget_guard import (
    BudgetGuard,
    BudgetGuardUnavailableError,
    CircuitBreakerOpenError,
    IdempotencyConflictError,
    LLMGateway,
    NeedsReconciliationError,
    ProviderCooldownError,
    ReconciliationError,
    reconcile_reservation,
)
from phase2_schema_contract import PHASE2_TABLE_NAMES, phase2_metadata


MODEL_ID = "testorg/model:free"


def _settings() -> Settings:
    return Settings(
        app_env="test",
        database_url=SecretStr("sqlite:///:memory:"),
        app_secret_key=SecretStr("test-secret-value-not-for-prod-123456"),
        openrouter_api_key=SecretStr("test-api-key"),
        openrouter_model=MODEL_ID,
    )


def _request(*, request_id=None, prompt: str = "Write a short post.") -> LLMExecutionRequest:
    return LLMExecutionRequest(
        request_id=request_id or uuid4(),
        project_id=1,
        request_category=RequestCategory.INITIAL_POST_PRODUCTION,
        messages=(ChatMessage(role="user", content=prompt),),
        max_output_tokens=256,
        temperature=0.2,
    )


@pytest.fixture
def billing_database():
    engine = build_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    session_factory = build_session_factory(engine)
    with session_factory() as session, session.begin():
        session.add(UserSettings(id=1))
        campaign = Campaign(title="Test campaign")
        session.add(campaign)
        session.flush()
        session.add(
            ContentProject(
                campaign_id=campaign.id,
                project_code="phase3-test-project",
                title="Test project",
            )
        )
        session.add(LLMBudgetLock(lock_key="global_llm", updated_at=utcnow()))
    try:
        yield session_factory
    finally:
        engine.dispose()


def _seed_dispatch_state(
    session_factory,
    *,
    reservation_status: str = "RESERVED",
    attempt_status: str = "RESERVED",
    expires_at=None,
) -> tuple[int, int]:
    now = utcnow()
    request = _request()
    with session_factory() as session, session.begin():
        reservation = LLMBudgetReservation(
            request_id=str(request.request_id),
            payload_hash="a" * 64,
            project_id=1,
            provider_name="mock",
            requested_model_id="test/mock:free",
            request_category=RequestCategory.INITIAL_POST_PRODUCTION.value,
            status=reservation_status,
            reserved_cost_usd=Decimal("0"),
            reserved_tokens=256,
            expires_at=expires_at or now + timedelta(minutes=5),
            created_at=now,
            updated_at=now,
        )
        session.add(reservation)
        session.flush()
        attempt = LLMRequestAttempt(
            reservation_id=reservation.id,
            attempt_number=1,
            status=attempt_status,
            created_at=now,
        )
        session.add(attempt)
        session.flush()
        return reservation.id, attempt.id


def test_request_is_immutable_and_rejects_non_openrouter_routes() -> None:
    request = _request()
    with pytest.raises(ValidationError):
        request.messages[0].content = "mutated"
    with pytest.raises(ValidationError):
        LLMExecutionRequest(
            **{
                **request.model_dump(),
                "provider_preference": "deepseek",
            }
        )


def test_settings_require_lease_longer_than_llm_timeout_and_margin() -> None:
    with pytest.raises(ValidationError, match="WORKER_LEASE_SECONDS"):
        Settings(
            app_env="test",
            database_url=SecretStr("sqlite:///:memory:"),
            worker_lease_seconds=30,
            worker_heartbeat_seconds=5,
        )


def test_dispatch_authorization_renews_lease_and_marks_attempt_submitted(
    billing_database,
) -> None:
    settings = _settings()
    guard = BudgetGuard(
        billing_database,
        settings,
        provider=MockLLMProvider(settings),
    )
    reservation_id, attempt_id = _seed_dispatch_state(billing_database)
    before = utcnow()

    guard._mark_submitted(
        reservation_id,
        attempt_id,
        remaining_deadline_seconds=45,
    )

    with billing_database() as session:
        reservation = session.get(LLMBudgetReservation, reservation_id)
        attempt = session.get(LLMRequestAttempt, attempt_id)
        expires_at = reservation.expires_at
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=before.tzinfo)
        assert expires_at >= before + timedelta(seconds=119)
        assert attempt.status == "SUBMITTED_TO_PROVIDER"
        assert attempt.submitted_to_provider_at is not None


def test_expired_reservation_is_recovered_before_dispatch(
    billing_database,
) -> None:
    settings = _settings()
    guard = BudgetGuard(
        billing_database,
        settings,
        provider=MockLLMProvider(settings),
    )
    reservation_id, attempt_id = _seed_dispatch_state(
        billing_database,
        expires_at=utcnow() - timedelta(seconds=1),
    )

    with pytest.raises(CircuitBreakerOpenError):
        guard._mark_submitted(
            reservation_id,
            attempt_id,
            remaining_deadline_seconds=10,
        )

    with billing_database() as session:
        reservation = session.get(LLMBudgetReservation, reservation_id)
        attempt = session.get(LLMRequestAttempt, attempt_id)
        ledger = session.scalar(
            select(LLMUsageLedger).where(
                LLMUsageLedger.reservation_id == reservation_id
            )
        )
        lock = session.get(LLMBudgetLock, "global_llm")
        assert reservation.status == "NEEDS_RECONCILIATION"
        assert attempt.status == "RECOVERED_EXPIRED"
        assert ledger.outcome_status == "NEEDS_RECONCILIATION"
        assert lock.circuit_broken_at is not None


@pytest.mark.parametrize(
    "reservation_status",
    ("NEEDS_RECONCILIATION", "RELEASED"),
)
def test_non_active_reservations_cannot_be_authorized_for_dispatch(
    billing_database,
    reservation_status: str,
) -> None:
    settings = _settings()
    guard = BudgetGuard(
        billing_database,
        settings,
        provider=MockLLMProvider(settings),
    )
    reservation_id, attempt_id = _seed_dispatch_state(
        billing_database,
        reservation_status=reservation_status,
    )

    with pytest.raises(BudgetGuardUnavailableError):
        guard._mark_submitted(
            reservation_id,
            attempt_id,
            remaining_deadline_seconds=10,
        )


@pytest.mark.parametrize("block_reason", ("circuit", "cooldown"))
def test_global_circuit_or_cooldown_blocks_dispatch_authorization(
    billing_database,
    block_reason: str,
) -> None:
    settings = _settings()
    guard = BudgetGuard(
        billing_database,
        settings,
        provider=MockLLMProvider(settings),
    )
    reservation_id, attempt_id = _seed_dispatch_state(billing_database)
    with billing_database() as session, session.begin():
        lock = session.get(LLMBudgetLock, "global_llm")
        if block_reason == "circuit":
            lock.circuit_broken_at = utcnow()
        else:
            lock.cooldown_until = utcnow() + timedelta(minutes=1)

    expected_error = (
        CircuitBreakerOpenError
        if block_reason == "circuit"
        else ProviderCooldownError
    )
    with pytest.raises(expected_error):
        guard._mark_submitted(
            reservation_id,
            attempt_id,
            remaining_deadline_seconds=10,
        )


def test_retry_authorization_renews_lease_before_creating_attempt(
    billing_database,
) -> None:
    settings = _settings()
    guard = BudgetGuard(
        billing_database,
        settings,
        provider=MockLLMProvider(settings),
    )
    reservation_id, _ = _seed_dispatch_state(
        billing_database,
        attempt_status="FAILED_BEFORE_SUBMISSION",
    )
    before = utcnow()

    retry_attempt_id = guard._create_retry_attempt_for_test(
        reservation_id,
        2,
        remaining_deadline_seconds=45,
    )

    assert retry_attempt_id is not None
    with billing_database() as session:
        reservation = session.get(LLMBudgetReservation, reservation_id)
        attempt = session.get(LLMRequestAttempt, retry_attempt_id)
        expires_at = reservation.expires_at
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=before.tzinfo)
        assert expires_at >= before + timedelta(seconds=119)
        assert attempt.attempt_number == 2
        assert attempt.status == "RESERVED"


@pytest.mark.parametrize(
    "block_reason",
    ("expired", "reconciled", "circuit", "cooldown", "deadline"),
)
def test_retry_authorization_rejects_expired_or_blocked_reservations(
    billing_database,
    block_reason: str,
) -> None:
    settings = _settings()
    guard = BudgetGuard(
        billing_database,
        settings,
        provider=MockLLMProvider(settings),
    )
    reservation_status = (
        "NEEDS_RECONCILIATION"
        if block_reason == "reconciled"
        else "RESERVED"
    )
    expires_at = (
        utcnow() - timedelta(seconds=1)
        if block_reason == "expired"
        else None
    )
    reservation_id, _ = _seed_dispatch_state(
        billing_database,
        reservation_status=reservation_status,
        attempt_status="FAILED_BEFORE_SUBMISSION",
        expires_at=expires_at,
    )
    if block_reason in ("circuit", "cooldown"):
        with billing_database() as session, session.begin():
            lock = session.get(LLMBudgetLock, "global_llm")
            assert lock is not None
            if block_reason == "circuit":
                lock.circuit_broken_at = utcnow()
            else:
                lock.cooldown_until = utcnow() + timedelta(minutes=1)

    retry_attempt_id = guard._create_retry_attempt_for_test(
        reservation_id,
        2,
        remaining_deadline_seconds=(
            0 if block_reason == "deadline" else 10
        ),
    )

    assert retry_attempt_id is None
    with billing_database() as session:
        reservation = session.get(LLMBudgetReservation, reservation_id)
        attempts = session.scalars(
            select(LLMRequestAttempt).where(
                LLMRequestAttempt.reservation_id == reservation_id
            )
        ).all()
        assert reservation is not None
        assert len(attempts) == 1
        if block_reason == "expired":
            lock = session.get(LLMBudgetLock, "global_llm")
            assert reservation.status == "NEEDS_RECONCILIATION"
            assert lock is not None
            assert lock.circuit_broken_at is not None
        elif block_reason == "reconciled":
            assert reservation.status == "NEEDS_RECONCILIATION"


def test_success_settles_and_replays_without_another_provider_call(
    billing_database,
) -> None:
    settings = _settings()
    provider = MockLLMProvider(settings)
    guard = BudgetGuard(billing_database, settings, provider=provider)
    request = _request()

    result = guard.execute_guarded(request)
    replay = guard.execute_guarded(request)

    assert isinstance(result, ProviderExecutionResult)
    assert isinstance(replay, IdempotentReplayResult)
    assert result.content == "Mock completion"
    assert replay.status == "SETTLED"
    assert provider.calls == 1
    with billing_database() as session:
        reservation = session.scalar(select(LLMBudgetReservation))
        ledger = session.scalar(select(LLMUsageLedger))
        assert reservation.status == "SETTLED"
        assert ledger.cost_status == CostStatus.VERIFIED_ZERO.value
        assert ledger.actual_cost_usd == Decimal("0.000000")


def test_reused_request_id_with_changed_payload_is_rejected(
    billing_database,
) -> None:
    settings = _settings()
    provider = MockLLMProvider(settings)
    guard = BudgetGuard(billing_database, settings, provider=provider)
    request_id = uuid4()
    guard.execute_guarded(_request(request_id=request_id))

    with pytest.raises(IdempotencyConflictError):
        guard.execute_guarded(
            _request(request_id=request_id, prompt="A different prompt.")
        )
    assert provider.calls == 1


def test_unexpected_charge_is_held_until_operator_reconciliation(
    billing_database,
) -> None:
    settings = _settings()
    usage = ProviderUsageMetadata(
        input_tokens=8,
        output_tokens=4,
        cached_tokens=0,
        total_tokens=12,
        reported_cost_usd=Decimal("0.000002"),
        cost_status=CostStatus.UNEXPECTED_CHARGE,
        usage_anomaly_reason="nonzero_cost",
        raw_usage_evidence={"cost": "0.000002"},
    )
    provider = MockLLMProvider(settings, usage=usage)
    guard = BudgetGuard(billing_database, settings, provider=provider)

    with pytest.raises(NeedsReconciliationError):
        guard.execute_guarded(_request())

    with billing_database() as session:
        reservation = session.scalar(select(LLMBudgetReservation))
        ledger = session.scalar(select(LLMUsageLedger))
        assert reservation.status == "NEEDS_RECONCILIATION"
        assert reservation.reserved_cost_usd == Decimal("0.000002")
        assert ledger.cost_status == CostStatus.UNEXPECTED_CHARGE.value
        assert ledger.actual_cost_usd == Decimal("0.000002")
        reservation_id = reservation.id

    with pytest.raises(ReconciliationError):
        reconcile_reservation(
            billing_database,
            reservation_id=reservation_id,
            operator_id="operator",
            resolution_action="CONFIRM_RELEASED",
            cost_delta_usd=Decimal("0"),
            resolved_cost_status=CostStatus.VERIFIED_ZERO,
            token_delta=0,
            reason="Cannot release a recorded charge.",
        )

    reconcile_reservation(
        billing_database,
        reservation_id=reservation_id,
        operator_id="operator",
        resolution_action="CONFIRM_SETTLED",
        cost_delta_usd=Decimal("0"),
        resolved_cost_status=CostStatus.UNEXPECTED_CHARGE,
        token_delta=0,
        reason="Provider dashboard confirmed charge.",
    )

    with billing_database() as session:
        reservation = session.get(LLMBudgetReservation, reservation_id)
        adjustment = session.scalar(select(LLMLedgerAdjustment))
        assert reservation.status == "SETTLED"
        assert reservation.reserved_cost_usd == Decimal("0.000000")
        assert adjustment.operator_id == "operator"


def test_inconsistent_usage_cannot_be_recorded_as_verified_zero(
    billing_database,
) -> None:
    settings = _settings()
    usage = ProviderUsageMetadata(
        input_tokens=9,
        output_tokens=4,
        cached_tokens=0,
        total_tokens=12,
        reported_cost_usd=Decimal("0"),
        cost_status=CostStatus.VERIFIED_ZERO,
        usage_anomaly_reason="inconsistent_token_usage",
        raw_usage_evidence={"cost": "0"},
    )
    provider = MockLLMProvider(settings, usage=usage)
    guard = BudgetGuard(billing_database, settings, provider=provider)

    with pytest.raises(NeedsReconciliationError):
        guard.execute_guarded(_request())

    with billing_database() as session:
        reservation = session.scalar(select(LLMBudgetReservation))
        ledger = session.scalar(select(LLMUsageLedger))
        assert reservation.status == "NEEDS_RECONCILIATION"
        assert ledger.cost_status == CostStatus.UNKNOWN.value
        assert ledger.actual_cost_usd == Decimal("0.000000")


@pytest.mark.parametrize(
    "provider_error",
    (
        ProviderTimeoutError("ambiguous response"),
        ProviderServerError("upstream failure", status_code=500),
        ProviderServerError(
            "service unavailable",
            status_code=503,
            retry_after_seconds=99_999,
        ),
        ProviderInvalidResponseError("invalid JSON", status_code=200),
    ),
)
def test_ambiguous_provider_failure_keeps_reservation_and_breaks_circuit(
    billing_database,
    provider_error,
) -> None:
    settings = _settings()
    provider = MockLLMProvider(settings, failures=(provider_error,))
    guard = BudgetGuard(billing_database, settings, provider=provider)

    with pytest.raises(NeedsReconciliationError):
        guard.execute_guarded(_request())

    with billing_database() as session:
        reservation = session.scalar(select(LLMBudgetReservation))
        lock = session.get(LLMBudgetLock, "global_llm")
        ledger = session.scalar(select(LLMUsageLedger))
        attempt = session.scalar(select(LLMRequestAttempt))
        assert reservation.status == "NEEDS_RECONCILIATION"
        assert lock.circuit_broken_at is not None
        assert ledger.cost_status == CostStatus.UNKNOWN.value
        assert ledger.actual_cost_usd is None
        assert attempt.status == "UNKNOWN_EXECUTION_OUTCOME"
        assert attempt.submitted_to_provider_at is not None
        assert provider.calls == 1
        if provider_error.status_code == 503:
            assert lock.cooldown_until is not None
        else:
            assert lock.cooldown_until is None


@pytest.mark.parametrize(
    "provider_error",
    (
        ProviderBadRequestError("bad request", status_code=400),
        ProviderAuthError("unauthorized", status_code=401),
        ProviderInsufficientCreditsError("insufficient credits", status_code=402),
        ProviderAuthError("forbidden", status_code=403),
        ProviderRateLimitError(
            "rate limited",
            status_code=429,
            retry_after_seconds=99_999,
        ),
    ),
)
def test_definitive_provider_rejections_release_without_breaking_circuit(
    billing_database,
    provider_error,
) -> None:
    settings = _settings()
    provider = MockLLMProvider(settings, failures=(provider_error,))
    guard = BudgetGuard(billing_database, settings, provider=provider)
    started_at = utcnow()

    with pytest.raises(type(provider_error)):
        guard.execute_guarded(_request())

    with billing_database() as session:
        reservation = session.scalar(select(LLMBudgetReservation))
        attempt = session.scalar(select(LLMRequestAttempt))
        ledger = session.scalar(select(LLMUsageLedger))
        lock = session.get(LLMBudgetLock, "global_llm")
        count = guard._attempt_count(
            session,
            start=started_at - timedelta(seconds=1),
            end=utcnow() + timedelta(seconds=1),
        )
        assert reservation.status == "RELEASED"
        assert attempt.status == "REJECTED_BY_PROVIDER"
        assert attempt.submitted_to_provider_at is not None
        assert attempt.http_status == provider_error.status_code
        assert ledger.decision == "PERMITTED"
        assert ledger.outcome_status == "PROVIDER_REJECTED"
        assert ledger.cost_status == CostStatus.UNKNOWN.value
        assert ledger.actual_cost_usd is None
        assert ledger.retry_count == 0
        assert lock.circuit_broken_at is None
        assert count == 1
        assert provider.calls == 1
        if provider_error.status_code == 429:
            cooldown_until = lock.cooldown_until
            assert cooldown_until is not None
            lock_updated_at = lock.updated_at
            if cooldown_until.tzinfo is None:
                cooldown_until = cooldown_until.replace(tzinfo=lock_updated_at.tzinfo or started_at.tzinfo)
            if lock_updated_at.tzinfo is None:
                lock_updated_at = lock_updated_at.replace(tzinfo=started_at.tzinfo)
            cooldown_seconds = (cooldown_until - lock_updated_at).total_seconds()
            assert 3599 <= cooldown_seconds <= 3600
        else:
            assert lock.cooldown_until is None


def test_rate_limit_cooldown_blocks_then_allows_a_new_request(
    billing_database,
) -> None:
    settings = _settings()
    provider = MockLLMProvider(
        settings,
        failures=(
            ProviderRateLimitError(
                "rate limited",
                status_code=429,
                retry_after_seconds=60,
            ),
        ),
    )
    guard = BudgetGuard(billing_database, settings, provider=provider)

    with pytest.raises(ProviderRateLimitError):
        guard.execute_guarded(_request())
    with pytest.raises(ProviderCooldownError):
        guard.execute_guarded(_request())
    assert provider.calls == 1

    with billing_database() as session, session.begin():
        lock = session.get(LLMBudgetLock, "global_llm")
        lock.cooldown_until = utcnow() - timedelta(seconds=1)

    result = guard.execute_guarded(_request())
    assert isinstance(result, ProviderExecutionResult)
    assert provider.calls == 2


def test_orm_audit_records_are_immutable(billing_database) -> None:
    with billing_database() as session, session.begin():
        ledger = LLMUsageLedger(
            request_id=str(uuid4()),
            provider_name="test",
            requested_model_id=MODEL_ID,
            request_category=RequestCategory.INITIAL_POST_PRODUCTION.value,
            decision="DENIED",
            outcome_status="REJECTED_BEFORE_RESERVATION",
            estimated_cost_usd=Decimal("0"),
            actual_cost_usd=None,
            cost_status=CostStatus.UNKNOWN.value,
            pricing_evidence={},
            raw_usage_evidence={},
            retry_count=0,
            recorded_at=utcnow(),
        )
        session.add(ledger)
        session.flush()
        ledger_id = ledger.id

    with billing_database() as session:
        ledger = session.get(LLMUsageLedger, ledger_id)
        ledger.failure_reason = "mutation"
        with pytest.raises(ValueError, match="append-only"):
            session.commit()
        session.rollback()


def _pricing_response() -> dict[str, object]:
    return {
        "data": {
            "id": "testorg/model",
            "endpoints": [
                {
                    "status": 0,
                    "tag": "trusted/provider",
                    "model_id": "testorg/model",
                    "name": "Free endpoint",
                    "context_length": 32768,
                    "max_completion_tokens": 4096,
                    "pricing": {"prompt": "0", "completion": "0"},
                }
            ],
        }
    }


def test_openrouter_uses_only_priced_endpoint_and_rejects_nonzero_pricing() -> None:
    settings = _settings()
    sent_requests: list[httpx.Request] = []
    def handler(request: httpx.Request) -> httpx.Response:
        sent_requests.append(request)
        if request.url.path.endswith("/endpoints"):
            return httpx.Response(200, json=_pricing_response())
        return httpx.Response(
            200,
            json={
                "model": MODEL_ID,
                "choices": [{"message": {"content": "Safe response"}}],
                "usage": {
                    "prompt_tokens": 7,
                    "completion_tokens": 3,
                    "total_tokens": 10,
                    "cost": "0",
                },
            },
        )

    client = httpx.Client(
        base_url=settings.openrouter_base_url.rstrip("/") + "/",
        transport=httpx.MockTransport(handler),
    )
    adapter = OpenRouterFreeAdapter(settings, client=client)
    receipt = adapter.verify_free_eligibility(MODEL_ID)
    result = adapter.execute(_request(), receipt, timeout_seconds=5)

    assert result.content == "Safe response"
    assert sent_requests[-1].url.path.endswith("/chat/completions")
    sent_body = sent_requests[-1].read().decode("utf-8")
    assert '"only":["trusted/provider"]' in sent_body
    assert '"allow_fallbacks":false' in sent_body

    def paid_handler(_: httpx.Request) -> httpx.Response:
        response = _pricing_response()
        data = response["data"]
        assert isinstance(data, dict)
        endpoints = data["endpoints"]
        assert isinstance(endpoints, list)
        endpoint = endpoints[0]
        assert isinstance(endpoint, dict)
        pricing = endpoint["pricing"]
        assert isinstance(pricing, dict)
        pricing["completion"] = "0.000001"
        return httpx.Response(200, json=response)

    paid_client = httpx.Client(
        base_url=settings.openrouter_base_url.rstrip("/") + "/",
        transport=httpx.MockTransport(paid_handler),
    )
    paid_adapter = OpenRouterFreeAdapter(settings, client=paid_client)
    with pytest.raises(BillingDeniedError):
        paid_adapter.verify_free_eligibility(MODEL_ID)
    paid_client.close()
    client.close()


def test_openrouter_router_alias_is_not_a_pinned_model() -> None:
    settings = _settings()
    adapter = OpenRouterFreeAdapter(settings)
    with pytest.raises(BillingDeniedError):
        adapter.verify_free_eligibility("openrouter/free")
    adapter.close()


@pytest.mark.parametrize(
    "base_url",
    (
        "http://openrouter.ai/api/v1",
        "https://openrouter.ai:8443/api/v1",
        "https://user:password@openrouter.ai/api/v1",
        "https://example.com/api/v1",
    ),
)
def test_openrouter_rejects_noncanonical_api_origins(base_url: str) -> None:
    settings = _settings().model_copy(update={"openrouter_base_url": base_url})
    with pytest.raises(ValueError):
        OpenRouterFreeAdapter(settings)


def test_nonzero_openrouter_usage_cost_is_not_mislabeled_as_usd() -> None:
    usage = OpenRouterFreeAdapter._parse_usage(
        {
            "prompt_tokens": 7,
            "completion_tokens": 3,
            "total_tokens": 10,
            "cost": "0.000002",
        },
        model_mismatch=False,
    )

    assert usage.cost_status is CostStatus.UNEXPECTED_CHARGE
    assert usage.reported_cost_usd is None
    assert usage.raw_usage_evidence["cost"] == "0.000002"


def test_app_lifespan_initializes_and_closes_the_gateway() -> None:
    app = create_app(_settings())

    with TestClient(app) as client:
        assert isinstance(app.state.llm_gateway, LLMGateway)
        assert client.get("/api/v1/health").json() == {"status": "ok"}


def test_phase3_migration_matches_metadata_and_downgrades_to_phase2(
    tmp_path: Path,
) -> None:
    database_file = tmp_path / "phase3_migration.db"
    backend_dir = Path(__file__).resolve().parents[1]
    alembic_config = AlembicConfig(
        str(backend_dir / "alembic" / "alembic.ini")
    )
    alembic_config.set_main_option(
        "sqlalchemy.url",
        f"sqlite:///{database_file.as_posix()}",
    )

    command.upgrade(alembic_config, "0001")
    engine = build_engine(f"sqlite:///{database_file.as_posix()}")
    try:
        with engine.connect() as connection:
            assert compare_metadata(
                MigrationContext.configure(connection),
                phase2_metadata,
            ) == []

        command.upgrade(alembic_config, "head")
        expected_tables = {
            "alembic_version",
            *PHASE2_TABLE_NAMES,
            "llm_budget_locks",
            "llm_budget_reservations",
            "llm_request_attempts",
            "llm_usage_ledger",
            "llm_ledger_adjustments",
        }
        assert set(inspect(engine).get_table_names()) == expected_tables
        with engine.connect() as connection:
            assert compare_metadata(
                MigrationContext.configure(connection),
                Base.metadata,
            ) == []
            trigger_names = set(
                connection.exec_driver_sql(
                    "SELECT name FROM sqlite_master WHERE type = 'trigger'"
                ).scalars()
            )
        assert trigger_names == {
            "trg_llm_usage_ledger_immutable_update",
            "trg_llm_usage_ledger_immutable_delete",
            "trg_llm_ledger_adjustments_immutable_update",
            "trg_llm_ledger_adjustments_immutable_delete",
        }

        session_factory = build_session_factory(engine)
        with session_factory() as session, session.begin():
            session.add(
                LLMUsageLedger(
                    request_id=str(uuid4()),
                    provider_name="test",
                    requested_model_id=MODEL_ID,
                    request_category=RequestCategory.INITIAL_POST_PRODUCTION.value,
                    decision="DENIED",
                    outcome_status="REJECTED_BEFORE_RESERVATION",
                    estimated_cost_usd=Decimal("0"),
                    actual_cost_usd=None,
                    cost_status=CostStatus.UNKNOWN.value,
                    pricing_evidence={},
                    raw_usage_evidence={},
                    retry_count=0,
                    recorded_at=utcnow(),
                )
            )
        with session_factory() as session:
            ledger_id = session.scalar(select(LLMUsageLedger.id))
            with pytest.raises(SQLAlchemyError):
                session.execute(
                    update(LLMUsageLedger)
                    .where(LLMUsageLedger.id == ledger_id)
                    .values(failure_reason="mutation")
                )
                session.commit()
            session.rollback()

        with session_factory() as session:
            session.add(UserSettings(id=2))
            with pytest.raises(SQLAlchemyError):
                session.commit()
            session.rollback()

        command.downgrade(alembic_config, "0001")
        assert set(inspect(engine).get_table_names()) == {
            "alembic_version",
            *PHASE2_TABLE_NAMES,
        }
        with engine.connect() as connection:
            assert compare_metadata(
                MigrationContext.configure(connection),
                phase2_metadata,
            ) == []
    finally:
        engine.dispose()
