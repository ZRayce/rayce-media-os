from __future__ import annotations

import logging
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config as AlembicConfig
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError

from app.config import SecretRedactingFilter, Settings
from app.db.models import (
    Base,
    Campaign,
    ContentProject,
    ProductionJob,
    RenderedMedia,
)
from app.db.session import build_engine, build_session_factory
from app.main import create_app


def _test_settings(database_url: str = "sqlite:///:memory:") -> Settings:
    return Settings(
        app_env="test",
        database_url=SecretStr(database_url),
        app_secret_key=SecretStr("test-secret-value-not-for-prod-123456"),
        openrouter_api_key=SecretStr("sk-or-secret-abc123"),
    )


def test_settings_rejects_sqlite_outside_test_environment() -> None:
    with pytest.raises(ValidationError):
        Settings(
            app_env="development",
            database_url=SecretStr("sqlite:///./local.db"),
        )


@pytest.mark.parametrize(
    "database_url",
    (
        "postgresql://user:password@ep-example.neon.tech/rayce?sslmode=require",
        "postgresql+psycopg://user:password@ep-example.neon.tech/rayce",
        "postgresql+psycopg://user:password@localhost/rayce?sslmode=require",
        "postgresql+psycopg://user:password@ep-example.neon.tech/?sslmode=require",
    ),
)
def test_settings_rejects_non_neon_or_non_tls_database_urls(
    database_url: str,
) -> None:
    with pytest.raises(ValidationError):
        Settings(
            app_env="development",
            database_url=SecretStr(database_url),
        )


def test_settings_rejects_placeholder_secret_in_production() -> None:
    with pytest.raises(ValidationError):
        Settings(
            app_env="production",
            database_url=SecretStr(
                "postgresql+psycopg://user:password@ep-example.neon.tech/"
                "rayce?sslmode=require"
            ),
            app_secret_key=SecretStr("replace-with-local-random-hex"),
        )


def test_settings_accepts_valid_production_database_and_secret() -> None:
    settings = Settings(
        app_env="production",
        database_url=SecretStr(
            "postgresql+psycopg://user:password@ep-example.neon.tech/"
            "rayce?sslmode=require"
        ),
        app_secret_key=SecretStr("a-random-production-secret-with-32-chars"),
    )

    assert settings.app_env == "production"


def test_secret_redacting_filter_masks_api_keys_and_database_url() -> None:
    database_url = "sqlite:///./super-secret-path.db"
    settings = _test_settings(database_url)
    secret_filter = SecretRedactingFilter(settings)
    record = logging.LogRecord(
        name="test",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="Error with %s and %s",
        args=("sk-or-secret-abc123", database_url),
        exc_info=None,
    )

    assert secret_filter.filter(record) is True
    assert "sk-or-secret-abc123" not in record.getMessage()
    assert "super-secret-path.db" not in record.getMessage()
    assert "[REDACTED]" in record.getMessage()


def test_health_endpoints_return_status_without_secrets() -> None:
    app = create_app(_test_settings())

    with TestClient(app) as client:
        for path in ("/health", "/api/v1/health"):
            response = client.get(path)

            assert response.status_code == 200
            body = response.json()
            assert body == {
                "status": "ok",
                "app_env": "test",
                "memory_profile": "8gb",
                "database": "connected",
                "paid_apis_allowed": False,
            }
            assert "sk-or-secret-abc123" not in response.text
            assert "test-secret-value" not in response.text
            assert "super-secret-path.db" not in response.text


def test_sqlite_engine_enables_foreign_key_constraints() -> None:
    engine = build_engine("sqlite:///:memory:")
    try:
        with engine.begin() as connection:
            connection.exec_driver_sql(
                "CREATE TABLE parent (id INTEGER PRIMARY KEY)"
            )
            connection.exec_driver_sql(
                "CREATE TABLE child (parent_id INTEGER REFERENCES parent(id))"
            )
            with pytest.raises(IntegrityError):
                connection.exec_driver_sql(
                    "INSERT INTO child (parent_id) VALUES (99)"
                )
    finally:
        engine.dispose()


def test_schema_constraints_and_worker_lease_fields() -> None:
    engine = build_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    session_factory = build_session_factory(engine)

    try:
        inspector = inspect(engine)
        tables = set(inspector.get_table_names())
        assert len(Base.metadata.tables) == 23
        assert tables == set(Base.metadata.tables)
        assert {
            "users_settings",
            "ai_provider_configs",
            "auxiliary_service_configs",
            "provider_model_catalog",
            "provider_model_pricing",
            "budget_locks",
            "campaigns",
            "content_projects",
            "production_jobs",
            "api_usage_ledger",
            "rendered_media",
            "publishing_packages",
        }.issubset(tables)

        job_columns = {
            column["name"] for column in inspector.get_columns("production_jobs")
        }
        assert {
            "worker_id",
            "lease_expires_at",
            "heartbeat_at",
            "attempt_count",
            "max_attempts",
            "next_attempt_at",
            "idempotency_key",
        }.issubset(job_columns)

        with session_factory() as session:
            campaign = Campaign(title="Fictional Campaign")
            session.add(campaign)
            session.flush()
            project = ContentProject(
                campaign_id=campaign.id,
                project_code="proj_001",
                title="Draft 1",
            )
            session.add(project)
            session.flush()

            session.add(
                ProductionJob(
                    project_id=project.id,
                    job_type="analyze",
                    idempotency_key="unique-job-1",
                )
            )
            session.commit()
            session.add(
                ProductionJob(
                    project_id=project.id,
                    job_type="analyze",
                    idempotency_key="unique-job-1",
                )
            )
            with pytest.raises(IntegrityError):
                session.commit()
            session.rollback()

            session.add(
                RenderedMedia(
                    project_id=project.id,
                    render_key="final_v1",
                    file_path="output/a.mp4",
                )
            )
            session.commit()
            session.add(
                RenderedMedia(
                    project_id=project.id,
                    render_key="final_v1",
                    file_path="output/b.mp4",
                )
            )
            with pytest.raises(IntegrityError):
                session.commit()
            session.rollback()
    finally:
        engine.dispose()


def test_alembic_upgrade_and_downgrade_round_trip(tmp_path: Path) -> None:
    database_file = tmp_path / "alembic_test.db"
    backend_dir = Path(__file__).resolve().parents[1]
    alembic_config = AlembicConfig(
        str(backend_dir / "alembic" / "alembic.ini")
    )
    alembic_config.set_main_option(
        "sqlalchemy.url",
        f"sqlite:///{database_file.as_posix()}",
    )

    command.upgrade(alembic_config, "head")
    engine = build_engine(f"sqlite:///{database_file.as_posix()}")
    try:
        upgraded_tables = set(inspect(engine).get_table_names())
        assert len(upgraded_tables - {"alembic_version"}) == 23
        assert "production_jobs" in upgraded_tables
        assert "api_usage_ledger" in upgraded_tables
    finally:
        engine.dispose()

    command.downgrade(alembic_config, "base")
    engine_after = build_engine(f"sqlite:///{database_file.as_posix()}")
    try:
        remaining_tables = set(inspect(engine_after).get_table_names())
        assert remaining_tables <= {"alembic_version"}
    finally:
        engine_after.dispose()
