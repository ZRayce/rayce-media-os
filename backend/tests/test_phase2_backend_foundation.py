from __future__ import annotations

import logging
from pathlib import Path

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config as AlembicConfig
from alembic.migration import MigrationContext
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError
from sqlalchemy import inspect, select
from sqlalchemy.exc import IntegrityError

from app.config import SecretRedactingFilter, Settings
from app.db.models import Base, Campaign, ContentProject, UserSettings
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


def test_unverified_disabled_provider_models_default_to_empty() -> None:
    settings = _test_settings()

    assert settings.deepseek_model == ""
    assert settings.groq_model == ""
    assert settings.anthropic_model == ""
    assert settings.gemini_model == ""


def test_secret_redaction_covers_args_exceptions_extra_and_database_password() -> None:
    database_url = (
        "postgresql+psycopg://dbuser:db%2Dpassword%2Dsecret@"
        "ep-example.neon.tech/rayce?sslmode=require"
    )
    settings = _test_settings(database_url)
    secret_filter = SecretRedactingFilter(settings)
    api_key = "sk-or-secret-abc123"
    db_password = "db-password-secret"

    try:
        raise RuntimeError(f"provider failed with {api_key} and {db_password}")
    except RuntimeError as error:
        record = logging.LogRecord(
            name="test",
            level=logging.ERROR,
            pathname=__file__,
            lineno=1,
            msg="request key=%s database password=%s",
            args=(api_key, db_password),
            exc_info=(type(error), error, error.__traceback__),
        )
    record.__dict__["request_context"] = {
        "authorization": api_key,
        "nested": ["password", (db_password,)],
    }

    assert secret_filter.filter(record) is True
    formatted_record = record.getMessage()
    structured_fields = repr(record.__dict__["request_context"])
    assert record.exc_text is not None

    assert api_key not in formatted_record
    assert db_password not in formatted_record
    assert api_key not in record.exc_text
    assert db_password not in record.exc_text
    assert record.exc_info is None
    assert api_key not in structured_fields
    assert db_password not in structured_fields
    assert "[REDACTED]" in formatted_record
    assert "[REDACTED]" in record.exc_text


def test_health_endpoints_return_only_minimal_liveness() -> None:
    app = create_app(
        _test_settings("sqlite:///./super-secret-health-path.db")
    )

    with TestClient(app) as client:
        for path in ("/health", "/api/v1/health"):
            response = client.get(path)

            assert response.status_code == 200
            assert response.json() == {"status": "ok"}
            assert not {
                "database",
                "app_env",
                "memory_profile",
                "paid_apis_allowed",
            }.intersection(response.json())
            assert "sk-or-secret-abc123" not in response.text
            assert "test-secret-value" not in response.text
            assert "super-secret-health-path.db" not in response.text
            assert "sk-or-secret-abc123" not in str(response.headers)
            assert "super-secret-health-path.db" not in str(response.headers)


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


def test_three_table_schema_enforces_unique_codes_and_cascade() -> None:
    engine = build_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    session_factory = build_session_factory(engine)

    try:
        assert set(inspect(engine).get_table_names()) == {
            "users_settings",
            "campaigns",
            "content_projects",
        }
        assert set(Base.metadata.tables) == {
            "users_settings",
            "campaigns",
            "content_projects",
        }

        with session_factory() as session:
            session.add(UserSettings())
            campaign = Campaign(title="Fictional Campaign")
            session.add(campaign)
            session.flush()
            project = ContentProject(
                campaign_id=campaign.id,
                project_code="proj_001",
                title="Draft 1",
            )
            session.add(project)
            session.commit()

            session.add(
                ContentProject(
                    campaign_id=campaign.id,
                    project_code="proj_001",
                    title="Duplicate project code",
                )
            )
            with pytest.raises(IntegrityError):
                session.commit()
            session.rollback()

            session.add(
                ContentProject(
                    campaign_id=999,
                    project_code="proj_invalid_campaign",
                    title="Invalid campaign",
                )
            )
            with pytest.raises(IntegrityError):
                session.commit()
            session.rollback()

            session.delete(campaign)
            session.commit()
            remaining_projects = session.scalars(
                select(ContentProject)
            ).all()
            assert remaining_projects == []
    finally:
        engine.dispose()


def test_alembic_upgrade_matches_metadata_and_downgrade_round_trips(
    tmp_path: Path,
) -> None:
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
        assert set(inspect(engine).get_table_names()) == {
            "alembic_version",
            "users_settings",
            "campaigns",
            "content_projects",
        }
        with engine.connect() as connection:
            migration_context = MigrationContext.configure(connection)
            assert compare_metadata(migration_context, Base.metadata) == []
    finally:
        engine.dispose()

    command.downgrade(alembic_config, "base")
    engine = build_engine(f"sqlite:///{database_file.as_posix()}")
    try:
        assert set(inspect(engine).get_table_names()) <= {"alembic_version"}
    finally:
        engine.dispose()
