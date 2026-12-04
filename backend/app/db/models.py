from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    event,
    ForeignKey,
    Index,
    Integer,
    JSON,
    Numeric,
    String,
    Text,
    UniqueConstraint,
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
    __table_args__ = (
        CheckConstraint("id = 1", name="ck_users_settings_singleton_id"),
    )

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


class LLMBudgetLock(Base):
    __tablename__ = "llm_budget_locks"

    lock_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    cooldown_until: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    circuit_broken_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    circuit_broken_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utcnow,
        onupdate=utcnow,
        nullable=False,
    )


class LLMBudgetReservation(Base):
    __tablename__ = "llm_budget_reservations"
    __table_args__ = (
        UniqueConstraint("request_id", name="uq_llm_res_request_id"),
        CheckConstraint(
            "status IN ('RESERVED', 'NEEDS_RECONCILIATION', 'SETTLED', 'RELEASED')",
            name="ck_llm_budget_reservations_status",
        ),
        CheckConstraint("reserved_tokens >= 0", name="ck_llm_res_reserved_tokens"),
        Index("ix_llm_res_status_expires", "status", "expires_at"),
        Index("ix_llm_res_created_status", "created_at", "status"),
        Index("ix_llm_res_project_category", "project_id", "request_category"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    request_id: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )
    payload_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    project_id: Mapped[int | None] = mapped_column(
        ForeignKey("content_projects.id", ondelete="SET NULL"),
        nullable=True,
    )
    provider_name: Mapped[str] = mapped_column(String(64), nullable=False)
    requested_model_id: Mapped[str] = mapped_column(String(160), nullable=False)
    request_category: Mapped[str] = mapped_column(String(40), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    reserved_cost_usd: Mapped[Decimal] = mapped_column(
        Numeric(12, 6),
        default=Decimal("0.000000"),
        nullable=False,
    )
    reserved_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )
    reconciliation_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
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


class LLMRequestAttempt(Base):
    __tablename__ = "llm_request_attempts"
    __table_args__ = (
        UniqueConstraint(
            "reservation_id",
            "attempt_number",
            name="uq_llm_attempt_res_num",
        ),
        CheckConstraint(
            "status IN ('RESERVED', 'SUBMITTED_TO_PROVIDER', 'SUCCEEDED', "
            "'FAILED_BEFORE_SUBMISSION', 'REJECTED_BY_PROVIDER', "
            "'UNKNOWN_EXECUTION_OUTCOME', "
            "'RECOVERED_EXPIRED')",
            name="ck_llm_request_attempts_status",
        ),
        CheckConstraint("attempt_number >= 1", name="ck_llm_attempt_number"),
        Index("ix_llm_attempts_created_status", "created_at", "status"),
        Index("ix_llm_attempts_submitted_at", "submitted_to_provider_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    reservation_id: Mapped[int] = mapped_column(
        ForeignKey("llm_budget_reservations.id", ondelete="RESTRICT"),
        nullable=False,
    )
    attempt_number: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    submitted_to_provider_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    http_status: Mapped[int | None] = mapped_column(Integer, nullable=True)
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    normalized_error_code: Mapped[str | None] = mapped_column(
        String(64),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utcnow,
        nullable=False,
    )


class LLMUsageLedger(Base):
    __tablename__ = "llm_usage_ledger"
    __table_args__ = (
        UniqueConstraint(
            "reservation_id",
            name="uq_llm_ledger_reservation_id",
        ),
        CheckConstraint(
            "decision IN ('PERMITTED', 'DENIED')",
            name="ck_llm_usage_ledger_decision",
        ),
        CheckConstraint(
            "outcome_status IN ('REJECTED_BEFORE_RESERVATION', 'SETTLED', "
            "'RELEASED_PRE_DISPATCH', 'PROVIDER_REJECTED', "
            "'NEEDS_RECONCILIATION')",
            name="ck_llm_usage_ledger_outcome",
        ),
        CheckConstraint(
            "cost_status IN ('VERIFIED_ZERO', 'ESTIMATED', 'UNKNOWN', "
            "'UNEXPECTED_CHARGE')",
            name="ck_llm_usage_ledger_cost_status",
        ),
        Index("ix_llm_ledger_recorded_decision", "recorded_at", "decision"),
        Index("ix_llm_ledger_project_id", "project_id"),
        Index("ix_llm_ledger_request_id", "request_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    request_id: Mapped[str] = mapped_column(String(64), nullable=False)
    reservation_id: Mapped[int | None] = mapped_column(
        ForeignKey("llm_budget_reservations.id", ondelete="RESTRICT"),
        nullable=True,
    )
    project_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    provider_name: Mapped[str] = mapped_column(String(64), nullable=False)
    requested_model_id: Mapped[str] = mapped_column(String(160), nullable=False)
    actual_model_id: Mapped[str | None] = mapped_column(
        String(160),
        nullable=True,
    )
    request_category: Mapped[str] = mapped_column(String(40), nullable=False)
    decision: Mapped[str] = mapped_column(String(16), nullable=False)
    outcome_status: Mapped[str] = mapped_column(String(32), nullable=False)
    input_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    output_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cached_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    estimated_cost_usd: Mapped[Decimal] = mapped_column(
        Numeric(12, 6),
        default=Decimal("0.000000"),
        nullable=False,
    )
    actual_cost_usd: Mapped[Decimal | None] = mapped_column(
        Numeric(12, 6),
        nullable=True,
    )
    cost_status: Mapped[str] = mapped_column(String(24), nullable=False)
    pricing_evidence: Mapped[dict[str, object]] = mapped_column(
        JSONType,
        default=dict,
        nullable=False,
    )
    raw_usage_evidence: Mapped[dict[str, object]] = mapped_column(
        JSONType,
        default=dict,
        nullable=False,
    )
    retry_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    failure_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utcnow,
        nullable=False,
    )


class LLMLedgerAdjustment(Base):
    __tablename__ = "llm_ledger_adjustments"
    __table_args__ = (
        CheckConstraint(
            "resolution_action IN ('CONFIRM_SETTLED', 'CONFIRM_RELEASED')",
            name="ck_llm_ledger_adjustments_action",
        ),
        CheckConstraint(
            "resolved_cost_status IN ('VERIFIED_ZERO', 'ESTIMATED', "
            "'UNEXPECTED_CHARGE')",
            name="ck_llm_ledger_adjustments_cost_status",
        ),
        Index("ix_llm_adj_ledger_id", "ledger_id"),
        Index("ix_llm_adj_reservation_id", "reservation_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ledger_id: Mapped[int] = mapped_column(
        ForeignKey("llm_usage_ledger.id", ondelete="RESTRICT"),
        nullable=False,
    )
    reservation_id: Mapped[int] = mapped_column(
        ForeignKey("llm_budget_reservations.id", ondelete="RESTRICT"),
        nullable=False,
    )
    operator_id: Mapped[str] = mapped_column(String(120), nullable=False)
    resolution_action: Mapped[str] = mapped_column(String(32), nullable=False)
    cost_delta_usd: Mapped[Decimal] = mapped_column(
        Numeric(12, 6),
        default=Decimal("0.000000"),
        nullable=False,
    )
    resolved_cost_status: Mapped[str] = mapped_column(
        String(24),
        nullable=False,
    )
    token_delta: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utcnow,
        nullable=False,
    )


def _prevent_audit_mutation(*_: object) -> None:
    raise ValueError("LLM audit records are append-only.")


for _audit_model in (LLMUsageLedger, LLMLedgerAdjustment):
    event.listen(_audit_model, "before_update", _prevent_audit_mutation)
    event.listen(_audit_model, "before_delete", _prevent_audit_mutation)
