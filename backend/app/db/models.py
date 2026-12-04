from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

from sqlalchemy import (
    Boolean,
    DateTime,
    ForeignKey,
    Integer,
    JSON,
    Numeric,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

JSONType = JSON().with_variant(JSONB(), "postgresql")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class UserSettings(Base):
    __tablename__ = "users_settings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    owner_name: Mapped[str] = mapped_column(String(120), default="Rayce", nullable=False)
    allow_paid_apis: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        nullable=False,
    )
    allow_paid_fallback: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        nullable=False,
    )
    max_daily_usd: Mapped[Decimal] = mapped_column(
        Numeric(12, 6),
        default=Decimal("0.000000"),
        nullable=False,
    )
    max_monthly_usd: Mapped[Decimal] = mapped_column(
        Numeric(12, 6),
        default=Decimal("0.000000"),
        nullable=False,
    )
    max_project_usd: Mapped[Decimal] = mapped_column(
        Numeric(12, 6),
        default=Decimal("0.000000"),
        nullable=False,
    )
    max_llm_calls_per_post: Mapped[int] = mapped_column(
        Integer,
        default=4,
        nullable=False,
    )
    max_llm_requests_per_day: Mapped[int] = mapped_column(
        Integer,
        default=30,
        nullable=False,
    )
    max_llm_requests_per_minute: Mapped[int] = mapped_column(
        Integer,
        default=10,
        nullable=False,
    )
    max_llm_concurrent_requests: Mapped[int] = mapped_column(
        Integer,
        default=1,
        nullable=False,
    )
    memory_profile: Mapped[str] = mapped_column(
        String(16),
        default="8gb",
        nullable=False,
    )
    render_settings: Mapped[dict[str, object]] = mapped_column(
        JSONType,
        default=dict,
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utcnow,
        onupdate=utcnow,
        nullable=False,
    )


class Campaign(Base):
    __tablename__ = "campaigns"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source: Mapped[str] = mapped_column(
        String(64),
        default="Noisy.la",
        nullable=False,
    )
    external_id: Mapped[str | None] = mapped_column(String(120), nullable=True)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    campaign_url: Mapped[str | None] = mapped_column(String(500), nullable=True)
    payout_info: Mapped[dict[str, object]] = mapped_column(
        JSONType,
        default=dict,
        nullable=False,
    )
    deadline_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    status: Mapped[str] = mapped_column(
        String(40),
        default="DRAFT",
        nullable=False,
    )
    structured_spec: Mapped[dict[str, object]] = mapped_column(
        JSONType,
        default=dict,
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utcnow,
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utcnow,
        onupdate=utcnow,
        nullable=False,
    )


class ContentProject(Base):
    __tablename__ = "content_projects"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    campaign_id: Mapped[int] = mapped_column(
        ForeignKey("campaigns.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    project_code: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    content_format: Mapped[str] = mapped_column(
        String(64),
        default="video",
        nullable=False,
    )
    status: Mapped[str] = mapped_column(
        String(40),
        default="CREATED",
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utcnow,
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utcnow,
        onupdate=utcnow,
        nullable=False,
    )
