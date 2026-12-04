from __future__ import annotations

import os
from datetime import timedelta
from pathlib import Path
from threading import Event, Thread
from uuid import uuid4

import pytest
from pydantic import SecretStr
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config as AlembicConfig
from alembic.migration import MigrationContext
from sqlalchemy import delete, inspect, select, text, update
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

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
from app.providers.llm.base import (
    ChatMessage,
    CostStatus,
    LLMExecutionRequest,
    ProviderExecutionResult,
    RequestCategory,
)
from app.providers.llm.mock import MockLLMProvider
from app.services.budget_guard import (
    BudgetGuard,
    BudgetLimitExceededError,
    CircuitBreakerOpenError,
)
from phase2_schema_contract import PHASE2_TABLE_NAMES, phase2_metadata


def test_postgres_migration_round_trip() -> None:
    database_url = os.getenv("POSTGRES_TEST_DATABASE_URL")
    if not database_url:
        pytest.skip(
            "POSTGRES_TEST_DATABASE_URL not set; "
            "run in GitHub Actions PostgreSQL service"
        )

    parsed_url = make_url(database_url)
    if parsed_url.drivername != "postgresql+psycopg":
        pytest.fail(
            "POSTGRES_TEST_DATABASE_URL must use postgresql+psycopg."
        )
    if parsed_url.host not in {"localhost", "127.0.0.1"}:
        pytest.fail(
            "POSTGRES_TEST_DATABASE_URL must target a local disposable PostgreSQL service."
        )
    if parsed_url.database != "rayce_test":
        pytest.fail(
            "POSTGRES_TEST_DATABASE_URL must target the dedicated rayce_test database."
        )

    backend_dir = Path(__file__).resolve().parents[1]
    alembic_config = AlembicConfig(
        str(backend_dir / "alembic" / "alembic.ini")
    )
    alembic_config.set_main_option(
        "sqlalchemy.url",
        database_url.replace("%", "%%"),
    )
    engine = build_engine(database_url)

    try:
        command.upgrade(alembic_config, "0001")
        inspector = inspect(engine)
        assert set(inspector.get_table_names()) == {
            "alembic_version",
            *PHASE2_TABLE_NAMES,
        }

        with engine.connect() as connection:
            json_columns = connection.execute(
                text(
                    "SELECT table_name, column_name, data_type "
                    "FROM information_schema.columns "
                    "WHERE table_schema = current_schema() "
                    "AND (table_name, column_name) IN ("
                    "('users_settings', 'render_settings'), "
                    "('campaigns', 'payout_info'), "
                    "('campaigns', 'structured_spec'))"
                )
            ).all()
            assert {
                (table_name, column_name): data_type
                for table_name, column_name, data_type in json_columns
            } == {
                ("users_settings", "render_settings"): "jsonb",
                ("campaigns", "payout_info"): "jsonb",
                ("campaigns", "structured_spec"): "jsonb",
            }

            migration_context = MigrationContext.configure(connection)
            assert compare_metadata(migration_context, phase2_metadata) == []

        project_columns = {
            column["name"]
            for column in inspector.get_columns("content_projects")
        }
        assert project_columns == {
            "id",
            "campaign_id",
            "project_code",
            "title",
            "content_format",
            "status",
            "created_at",
            "updated_at",
        }
        indexes = {
            index["name"] for index in inspector.get_indexes("content_projects")
        }
        assert "ix_content_projects_campaign_id" in indexes

        with Session(engine) as session:
            campaign = Campaign(title="PostgreSQL migration fixture")
            session.add(campaign)
            session.flush()
            campaign_id = campaign.id
            session.add(
                ContentProject(
                    campaign_id=campaign_id,
                    project_code="postgres-project-1",
                    title="Migration fixture project",
                )
            )
            session.commit()

            session.add(
                ContentProject(
                    campaign_id=campaign_id,
                    project_code="postgres-project-1",
                    title="Duplicate project code",
                )
            )
            with pytest.raises(IntegrityError):
                session.commit()
            session.rollback()

            session.add(
                ContentProject(
                    campaign_id=-1,
                    project_code="postgres-invalid-campaign",
                    title="Invalid campaign",
                )
            )
            with pytest.raises(IntegrityError):
                session.commit()
            session.rollback()

            session.execute(
                delete(Campaign).where(Campaign.id == campaign_id)
            )
            session.commit()
            assert session.scalars(select(ContentProject)).all() == []

        command.downgrade(alembic_config, "base")
        assert set(inspect(engine).get_table_names()) <= {"alembic_version"}

        command.upgrade(alembic_config, "0001")
        assert PHASE2_TABLE_NAMES.issubset(
            set(inspect(engine).get_table_names())
        )
    finally:
        engine.dispose()


def test_postgres_phase3_migration_triggers_and_concurrency() -> None:
    database_url = os.getenv("POSTGRES_TEST_DATABASE_URL")
    if not database_url:
        pytest.skip(
            "POSTGRES_TEST_DATABASE_URL not set; "
            "run in GitHub Actions PostgreSQL service"
        )

    parsed_url = make_url(database_url)
    if (
        parsed_url.drivername != "postgresql+psycopg"
        or parsed_url.host not in {"localhost", "127.0.0.1"}
        or parsed_url.database != "rayce_test"
    ):
        pytest.fail(
            "POSTGRES_TEST_DATABASE_URL must target the local disposable rayce_test database."
        )

    backend_dir = Path(__file__).resolve().parents[1]
    alembic_config = AlembicConfig(
        str(backend_dir / "alembic" / "alembic.ini")
    )
    alembic_config.set_main_option(
        "sqlalchemy.url",
        database_url.replace("%", "%%"),
    )
    engine = build_engine(database_url)
    try:
        command.upgrade(alembic_config, "head")
        with engine.connect() as connection:
            assert compare_metadata(
                MigrationContext.configure(connection),
                Base.metadata,
            ) == []
            trigger_count = connection.execute(
                text(
                    "SELECT COUNT(*) FROM pg_trigger "
                    "WHERE tgname IN ("
                    "'trg_llm_usage_ledger_immutable', "
                    "'trg_llm_ledger_adjustments_immutable'"
                    ") AND NOT tgisinternal"
                )
            ).scalar_one()
            assert trigger_count == 2

        session_factory = build_session_factory(engine)
        with session_factory() as session, session.begin():
            ledger = LLMUsageLedger(
                request_id=str(uuid4()),
                provider_name="test",
                requested_model_id="test/mock:free",
                request_category=RequestCategory.INITIAL_POST_PRODUCTION.value,
                decision="DENIED",
                outcome_status="REJECTED_BEFORE_RESERVATION",
                estimated_cost_usd=0,
                actual_cost_usd=None,
                cost_status=CostStatus.UNKNOWN.value,
                pricing_evidence={},
                raw_usage_evidence={},
                retry_count=0,
            )
            session.add(ledger)
            session.flush()
            ledger_id = ledger.id
        with session_factory() as session:
            with pytest.raises(SQLAlchemyError):
                session.execute(
                    update(LLMUsageLedger)
                    .where(LLMUsageLedger.id == ledger_id)
                    .values(failure_reason="mutation")
                )
                session.commit()
            session.rollback()

            session.add(UserSettings(id=2))
            with pytest.raises(IntegrityError):
                session.commit()
            session.rollback()

        with session_factory() as session, session.begin():
            settings_row = session.get(UserSettings, 1)
            if settings_row is None:
                session.add(UserSettings(id=1))
            campaign = Campaign(title="Phase 3 concurrency fixture")
            session.add(campaign)
            session.flush()
            project = ContentProject(
                campaign_id=campaign.id,
                project_code=f"phase3-{uuid4()}",
                title="Concurrency fixture",
            )
            session.add(project)
            session.flush()
            project_id = project.id

        settings = Settings(
            app_env="test",
            database_url=SecretStr(database_url),
            app_secret_key=SecretStr(
                "test-secret-value-not-for-prod-123456"
            ),
            max_llm_concurrent_requests=1,
        )
        started = Event()
        release = Event()
        provider = MockLLMProvider(
            settings,
            started_event=started,
            release_event=release,
        )
        guard = BudgetGuard(session_factory, settings, provider=provider)

        def request() -> LLMExecutionRequest:
            return LLMExecutionRequest(
                request_id=uuid4(),
                project_id=project_id,
                request_category=RequestCategory.INITIAL_POST_PRODUCTION,
                messages=(
                    ChatMessage(role="user", content="Write a short post."),
                ),
                max_output_tokens=128,
                temperature=0.2,
            )

        first_request = request()
        results: list[object] = []
        failures: list[Exception] = []
        second_failures: list[Exception] = []
        second_finished = Event()

        def execute_first() -> None:
            try:
                results.append(guard.execute_guarded(first_request))
            except Exception as exc:
                failures.append(exc)

        def execute_second() -> None:
            try:
                guard.execute_guarded(request())
            except Exception as exc:
                second_failures.append(exc)
            finally:
                second_finished.set()

        worker = Thread(target=execute_first)
        worker.start()
        second_worker = Thread(target=execute_second)
        try:
            assert started.wait(timeout=10)
            second_worker.start()
            assert second_finished.wait(timeout=10)
        finally:
            release.set()
            worker.join(timeout=15)
            if second_worker.ident is not None:
                second_worker.join(timeout=15)
        assert not worker.is_alive()
        assert not second_worker.is_alive()
        assert failures == []
        assert len(second_failures) == 1
        assert isinstance(second_failures[0], BudgetLimitExceededError)
        assert len(results) == 1
        assert isinstance(results[0], ProviderExecutionResult)
        assert provider.calls == 1

        with session_factory() as session:
            reservation = session.scalar(
                select(LLMBudgetReservation).where(
                    LLMBudgetReservation.request_id
                    == str(first_request.request_id)
                )
            )
            assert reservation is not None
            historical_ledger = session.scalar(
                select(LLMUsageLedger).where(
                    LLMUsageLedger.reservation_id == reservation.id
                )
            )
            assert historical_ledger is not None
            historical_reservation_id = reservation.id
            historical_ledger_id = historical_ledger.id
        with session_factory() as session, session.begin():
            adjustment = LLMLedgerAdjustment(
                ledger_id=historical_ledger_id,
                reservation_id=historical_reservation_id,
                operator_id="postgres-test",
                resolution_action="CONFIRM_SETTLED",
                cost_delta_usd=0,
                resolved_cost_status=CostStatus.VERIFIED_ZERO.value,
                token_delta=0,
                reason="Immutable-trigger fixture.",
                created_at=utcnow(),
            )
            session.add(adjustment)
            session.flush()
            adjustment_id = adjustment.id

        mutation_statements = (
            update(LLMUsageLedger)
            .where(LLMUsageLedger.id == historical_ledger_id)
            .values(failure_reason="mutation"),
            delete(LLMUsageLedger).where(
                LLMUsageLedger.id == historical_ledger_id
            ),
            update(LLMLedgerAdjustment)
            .where(LLMLedgerAdjustment.id == adjustment_id)
            .values(reason="mutation"),
            delete(LLMLedgerAdjustment).where(
                LLMLedgerAdjustment.id == adjustment_id
            ),
        )
        for statement in mutation_statements:
            with session_factory() as session:
                with pytest.raises(SQLAlchemyError) as error:
                    session.execute(statement)
                    session.commit()
                assert "LLM audit records are append-only" in str(error.value)
                session.rollback()

        breaker_locked = Event()
        release_breaker = Event()
        authorization_finished = Event()
        breaker_failures: list[Exception] = []
        authorization_failures: list[Exception] = []
        with session_factory() as session, session.begin():
            race_reservation = LLMBudgetReservation(
                request_id=str(uuid4()),
                payload_hash="b" * 64,
                project_id=project_id,
                provider_name="mock",
                requested_model_id="test/mock:free",
                request_category=RequestCategory.INITIAL_POST_PRODUCTION.value,
                status="RESERVED",
                reserved_cost_usd=0,
                reserved_tokens=1,
                expires_at=utcnow() + timedelta(minutes=5),
                created_at=utcnow(),
                updated_at=utcnow(),
            )
            session.add(race_reservation)
            session.flush()
            race_attempt = LLMRequestAttempt(
                reservation_id=race_reservation.id,
                attempt_number=1,
                status="RESERVED",
                created_at=utcnow(),
            )
            session.add(race_attempt)
            session.flush()
            race_reservation_id = race_reservation.id
            race_attempt_id = race_attempt.id

        def trip_circuit_breaker() -> None:
            try:
                with session_factory() as session, session.begin():
                    lock = session.scalar(
                        select(LLMBudgetLock)
                        .where(LLMBudgetLock.lock_key == "global_llm")
                        .with_for_update()
                    )
                    if lock is None:
                        raise RuntimeError("global LLM budget lock is missing")
                    lock.circuit_broken_at = utcnow()
                    lock.circuit_broken_reason = "concurrent_test"
                    breaker_locked.set()
                    if not release_breaker.wait(timeout=10):
                        raise TimeoutError("authorization test did not release lock")
            except Exception as exc:
                breaker_failures.append(exc)

        def authorize_dispatch() -> None:
            try:
                guard._mark_submitted(
                    race_reservation_id,
                    race_attempt_id,
                    remaining_deadline_seconds=30,
                )
            except Exception as exc:
                authorization_failures.append(exc)
            finally:
                authorization_finished.set()

        breaker_worker = Thread(target=trip_circuit_breaker)
        breaker_worker.start()
        assert breaker_locked.wait(timeout=10)
        authorization_worker = Thread(target=authorize_dispatch)
        authorization_worker.start()
        authorization_completed_while_locked = authorization_finished.wait(
            timeout=0.25
        )
        release_breaker.set()
        breaker_worker.join(timeout=15)
        authorization_worker.join(timeout=15)
        assert not breaker_worker.is_alive()
        assert not authorization_worker.is_alive()
        assert breaker_failures == []
        assert not authorization_completed_while_locked
        assert len(authorization_failures) == 1
        assert isinstance(authorization_failures[0], CircuitBreakerOpenError)
        with session_factory() as session:
            race_attempt = session.get(LLMRequestAttempt, race_attempt_id)
            assert race_attempt is not None
            assert race_attempt.status == "RESERVED"
            assert race_attempt.submitted_to_provider_at is None
        assert provider.calls == 1

        with session_factory() as session, session.begin():
            session.execute(
                delete(Campaign).where(Campaign.id == project.campaign_id)
            )
        with session_factory() as session:
            assert session.get(ContentProject, project_id) is None
            reservation = session.get(
                LLMBudgetReservation,
                historical_reservation_id,
            )
            historical_ledger = session.get(
                LLMUsageLedger,
                historical_ledger_id,
            )
            assert reservation is not None
            assert historical_ledger is not None
            assert reservation.project_id is None
            assert historical_ledger.project_id == project_id
        command.downgrade(alembic_config, "0001")
    finally:
        engine.dispose()
