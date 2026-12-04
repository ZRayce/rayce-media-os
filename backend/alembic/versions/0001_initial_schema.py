"""Create the Phase 2 persistence baseline.

Revision ID: 0001
Revises:
Create Date: 2026-12-04
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

json_type = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def upgrade() -> None:
    op.create_table(
        "users_settings",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("owner_name", sa.String(length=120), nullable=False),
        sa.Column("allow_paid_apis", sa.Boolean(), nullable=False),
        sa.Column("allow_paid_fallback", sa.Boolean(), nullable=False),
        sa.Column("max_daily_usd", sa.Numeric(precision=12, scale=6), nullable=False),
        sa.Column("max_monthly_usd", sa.Numeric(precision=12, scale=6), nullable=False),
        sa.Column("max_project_usd", sa.Numeric(precision=12, scale=6), nullable=False),
        sa.Column("max_llm_calls_per_post", sa.Integer(), nullable=False),
        sa.Column("max_llm_requests_per_day", sa.Integer(), nullable=False),
        sa.Column("max_llm_requests_per_minute", sa.Integer(), nullable=False),
        sa.Column("max_llm_concurrent_requests", sa.Integer(), nullable=False),
        sa.Column("memory_profile", sa.String(length=16), nullable=False),
        sa.Column("render_settings", json_type, nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "campaigns",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("source", sa.String(length=64), nullable=False),
        sa.Column("external_id", sa.String(length=120), nullable=True),
        sa.Column("title", sa.String(length=200), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("campaign_url", sa.String(length=500), nullable=True),
        sa.Column("payout_info", json_type, nullable=False),
        sa.Column("deadline_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("status", sa.String(length=40), nullable=False),
        sa.Column("structured_spec", json_type, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "content_projects",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("campaign_id", sa.Integer(), nullable=False),
        sa.Column("project_code", sa.String(length=64), nullable=False),
        sa.Column("title", sa.String(length=200), nullable=False),
        sa.Column("content_format", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=40), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["campaign_id"],
            ["campaigns.id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("project_code"),
    )
    op.create_index(
        "ix_content_projects_campaign_id",
        "content_projects",
        ["campaign_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_content_projects_campaign_id", table_name="content_projects")
    op.drop_table("content_projects")
    op.drop_table("campaigns")
    op.drop_table("users_settings")
