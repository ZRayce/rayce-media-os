from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

phase2_metadata = sa.MetaData()
phase2_json_type = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")

sa.Table(
    "users_settings",
    phase2_metadata,
    sa.Column("id", sa.Integer(), nullable=False),
    sa.Column("owner_name", sa.String(length=120), nullable=False),
    sa.Column("allow_paid_apis", sa.Boolean(), nullable=False),
    sa.Column("allow_paid_fallback", sa.Boolean(), nullable=False),
    sa.Column("max_daily_usd", sa.Numeric(12, 6), nullable=False),
    sa.Column("max_monthly_usd", sa.Numeric(12, 6), nullable=False),
    sa.Column("max_project_usd", sa.Numeric(12, 6), nullable=False),
    sa.Column("max_llm_calls_per_post", sa.Integer(), nullable=False),
    sa.Column("max_llm_requests_per_day", sa.Integer(), nullable=False),
    sa.Column("max_llm_requests_per_minute", sa.Integer(), nullable=False),
    sa.Column("max_llm_concurrent_requests", sa.Integer(), nullable=False),
    sa.Column("memory_profile", sa.String(length=16), nullable=False),
    sa.Column("render_settings", phase2_json_type, nullable=False),
    sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    sa.PrimaryKeyConstraint("id"),
)

sa.Table(
    "campaigns",
    phase2_metadata,
    sa.Column("id", sa.Integer(), nullable=False),
    sa.Column("source", sa.String(length=64), nullable=False),
    sa.Column("external_id", sa.String(length=120), nullable=True),
    sa.Column("title", sa.String(length=200), nullable=False),
    sa.Column("description", sa.Text(), nullable=False),
    sa.Column("campaign_url", sa.String(length=500), nullable=True),
    sa.Column("payout_info", phase2_json_type, nullable=False),
    sa.Column("deadline_at", sa.DateTime(timezone=True), nullable=True),
    sa.Column("status", sa.String(length=40), nullable=False),
    sa.Column("structured_spec", phase2_json_type, nullable=False),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    sa.PrimaryKeyConstraint("id"),
)

sa.Table(
    "content_projects",
    phase2_metadata,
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

sa.Index(
    "ix_content_projects_campaign_id",
    phase2_metadata.tables["content_projects"].c.campaign_id,
)

PHASE2_TABLE_NAMES = frozenset(
    {"users_settings", "campaigns", "content_projects"}
)
