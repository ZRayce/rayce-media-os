from __future__ import annotations

import os
from pathlib import Path

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config as AlembicConfig
from alembic.migration import MigrationContext
from sqlalchemy import delete, inspect, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models import Base, Campaign, ContentProject
from app.db.session import build_engine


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
        command.upgrade(alembic_config, "head")
        inspector = inspect(engine)
        assert set(inspector.get_table_names()) == {
            "alembic_version",
            "users_settings",
            "campaigns",
            "content_projects",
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
            assert compare_metadata(migration_context, Base.metadata) == []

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

        command.upgrade(alembic_config, "head")
        assert {
            "users_settings",
            "campaigns",
            "content_projects",
        }.issubset(set(inspect(engine).get_table_names()))
    finally:
        engine.dispose()
