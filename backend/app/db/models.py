from __future__ import annotations

import enum
from datetime import datetime, timezone
from decimal import Decimal

from sqlalchemy import (
    Boolean,
    DateTime,
    Enum as SAEnum,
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


class BillingClassification(str, enum.Enum):
    FREE_CONFIRMED = "FREE_CONFIRMED"
    PAID = "PAID"
    UNKNOWN = "UNKNOWN"
    UNVERIFIED = "UNVERIFIED"


class RequestCategory(str, enum.Enum):
    INITIAL_POST_PRODUCTION = "INITIAL_POST_PRODUCTION"
    CAMPAIGN_ANALYSIS = "CAMPAIGN_ANALYSIS"
    ANALYTICS = "ANALYTICS"
    PROVIDER_EVALUATION = "PROVIDER_EVALUATION"
    MANUAL_REVISION = "MANUAL_REVISION"
    AUXILIARY_SERVICE = "AUXILIARY_SERVICE"


class DispatchState(str, enum.Enum):
    LOCAL_BLOCKED = "LOCAL_BLOCKED"
    PRE_DISPATCH_FAILED = "PRE_DISPATCH_FAILED"
    DISPATCHED = "DISPATCHED"


class ReservationStatus(str, enum.Enum):
    RESERVED = "RESERVED"
    COMMITTED = "COMMITTED"
    RELEASED = "RELEASED"
    NEEDS_RECONCILIATION = "NEEDS_RECONCILIATION"


class CostStatus(str, enum.Enum):
    VERIFIED = "VERIFIED"
    ESTIMATED = "ESTIMATED"
    UNKNOWN = "UNKNOWN"


class RequirementClassification(str, enum.Enum):
    MANDATORY = "MANDATORY"
    RECOMMENDED = "RECOMMENDED"
    OPTIONAL = "OPTIONAL"
    PROHIBITED = "PROHIBITED"
    UNCLEAR = "UNCLEAR"


class ComplianceStatus(str, enum.Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    MANUAL_REVIEW = "MANUAL_REVIEW"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class JobStatus(str, enum.Enum):
    QUEUED = "QUEUED"
    ANALYZING = "ANALYZING"
    RESEARCHING = "RESEARCHING"
    CONCEPT_DEVELOPMENT = "CONCEPT_DEVELOPMENT"
    SCRIPTING = "SCRIPTING"
    ASSET_GENERATION = "ASSET_GENERATION"
    EDITING = "EDITING"
    RENDERING = "RENDERING"
    QUALITY_CHECK = "QUALITY_CHECK"
    COMPLIANCE_CHECK = "COMPLIANCE_CHECK"
    READY_FOR_REVIEW = "READY_FOR_REVIEW"
    PAUSED_QUOTA_EXHAUSTED = "PAUSED_QUOTA_EXHAUSTED"
    PAUSED_BUDGET_EXCEEDED = "PAUSED_BUDGET_EXCEEDED"
    PAUSED_APP_LIMIT_REACHED = "PAUSED_APP_LIMIT_REACHED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class UserSettings(Base):
    __tablename__ = "users_settings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    owner_name: Mapped[str] = mapped_column(String(120), default="Rayce", nullable=False)
    allow_paid_apis: Mapped[bool] = mapped_column(
        Boolean, default=False, nullable=False
    )
    allow_paid_fallback: Mapped[bool] = mapped_column(
        Boolean, default=False, nullable=False
    )
    max_daily_usd: Mapped[Decimal] = mapped_column(
        Numeric(12, 6), default=Decimal("0.000000"), nullable=False
    )
    max_monthly_usd: Mapped[Decimal] = mapped_column(
        Numeric(12, 6), default=Decimal("0.000000"), nullable=False
    )
    max_project_usd: Mapped[Decimal] = mapped_column(
        Numeric(12, 6), default=Decimal("0.000000"), nullable=False
    )
    max_llm_calls_per_post: Mapped[int] = mapped_column(
        Integer, default=4, nullable=False
    )
    max_llm_requests_per_day: Mapped[int] = mapped_column(
        Integer, default=30, nullable=False
    )
    max_llm_requests_per_minute: Mapped[int] = mapped_column(
        Integer, default=10, nullable=False
    )
    max_llm_concurrent_requests: Mapped[int] = mapped_column(
        Integer, default=1, nullable=False
    )
    memory_profile: Mapped[str] = mapped_column(
        String(16), default="8gb", nullable=False
    )
    render_settings: Mapped[dict] = mapped_column(
        JSONType, default=dict, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )


class AIProviderConfig(Base):
    """Provider settings store env var names, never raw API keys."""

    __tablename__ = "ai_provider_configs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    provider_name: Mapped[str] = mapped_column(
        String(64), unique=True, nullable=False
    )
    enabled: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    priority: Mapped[int] = mapped_column(Integer, default=100, nullable=False)
    selected_model: Mapped[str] = mapped_column(
        String(160), default="", nullable=False
    )
    api_key_env_var: Mapped[str] = mapped_column(String(80), nullable=False)
    billing_classification: Mapped[BillingClassification] = mapped_column(
        SAEnum(BillingClassification, native_enum=False),
        default=BillingClassification.UNKNOWN,
        nullable=False,
    )
    quota_exhausted: Mapped[bool] = mapped_column(
        Boolean, default=False, nullable=False
    )
    cooldown_until: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    billing_verified_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    billing_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )


class AuxiliaryServiceConfig(Base):
    __tablename__ = "auxiliary_service_configs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    service_name: Mapped[str] = mapped_column(
        String(80), unique=True, nullable=False
    )
    enabled: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    billing_classification: Mapped[BillingClassification] = mapped_column(
        SAEnum(BillingClassification, native_enum=False),
        default=BillingClassification.UNKNOWN,
        nullable=False,
    )
    estimated_cost_per_call_usd: Mapped[Decimal | None] = mapped_column(
        Numeric(12, 6), nullable=True
    )
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )


class ProviderModelCatalog(Base):
    """Model discovery metadata is separate from billing verification."""

    __tablename__ = "provider_model_catalog"
    __table_args__ = (
        UniqueConstraint(
            "provider_name", "model_id", name="uq_provider_catalog_model"
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    provider_name: Mapped[str] = mapped_column(String(64), nullable=False)
    model_id: Mapped[str] = mapped_column(String(160), nullable=False)
    in_catalog: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    catalog_checked_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )
    raw_capabilities: Mapped[dict] = mapped_column(
        JSONType, default=dict, nullable=False
    )


class ProviderModelPricing(Base):
    __tablename__ = "provider_model_pricing"
    __table_args__ = (
        UniqueConstraint(
            "provider_name", "model_id", name="uq_provider_pricing_model"
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    provider_name: Mapped[str] = mapped_column(String(64), nullable=False)
    model_id: Mapped[str] = mapped_column(String(160), nullable=False)
    input_per_1m_usd: Mapped[Decimal] = mapped_column(Numeric(12, 6), nullable=False)
    output_per_1m_usd: Mapped[Decimal] = mapped_column(
        Numeric(12, 6), nullable=False
    )
    cached_input_per_1m_usd: Mapped[Decimal] = mapped_column(
        Numeric(12, 6), default=Decimal("0.000000"), nullable=False
    )
    pricing_verified_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    source_note: Mapped[str | None] = mapped_column(String(255), nullable=True)


class BudgetLock(Base):
    __tablename__ = "budget_locks"

    lock_name: Mapped[str] = mapped_column(String(64), primary_key=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )


class Campaign(Base):
    __tablename__ = "campaigns"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source: Mapped[str] = mapped_column(
        String(64), default="Noisy.la", nullable=False
    )
    external_id: Mapped[str | None] = mapped_column(String(120), nullable=True)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    campaign_url: Mapped[str | None] = mapped_column(String(500), nullable=True)
    payout_info: Mapped[dict] = mapped_column(JSONType, default=dict, nullable=False)
    deadline_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    status: Mapped[str] = mapped_column(String(40), default="DRAFT", nullable=False)
    structured_spec: Mapped[dict] = mapped_column(
        JSONType, default=dict, nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )


class CampaignRequirement(Base):
    __tablename__ = "campaign_requirements"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    campaign_id: Mapped[int] = mapped_column(
        ForeignKey("campaigns.id", ondelete="CASCADE"), index=True, nullable=False
    )
    category: Mapped[str] = mapped_column(String(64), nullable=False)
    rule_text: Mapped[str] = mapped_column(Text, nullable=False)
    classification: Mapped[RequirementClassification] = mapped_column(
        SAEnum(RequirementClassification, native_enum=False), nullable=False
    )
    owner_confirmed: Mapped[bool] = mapped_column(
        Boolean, default=False, nullable=False
    )
    rule_metadata: Mapped[dict] = mapped_column(
        JSONType, default=dict, nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )


class CampaignAsset(Base):
    __tablename__ = "campaign_assets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    campaign_id: Mapped[int] = mapped_column(
        ForeignKey("campaigns.id", ondelete="CASCADE"), index=True, nullable=False
    )
    asset_type: Mapped[str] = mapped_column(String(40), nullable=False)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    storage_path: Mapped[str] = mapped_column(String(500), nullable=False)
    license_status: Mapped[str] = mapped_column(
        String(80), default="CAMPAIGN_PROVIDED", nullable=False
    )
    metadata_json: Mapped[dict] = mapped_column(
        JSONType, default=dict, nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )


class ContentProject(Base):
    __tablename__ = "content_projects"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    campaign_id: Mapped[int] = mapped_column(
        ForeignKey("campaigns.id", ondelete="CASCADE"), index=True, nullable=False
    )
    project_code: Mapped[str] = mapped_column(
        String(64), unique=True, nullable=False
    )
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    content_format: Mapped[str] = mapped_column(
        String(64), default="video", nullable=False
    )
    status: Mapped[str] = mapped_column(
        String(40), default="CREATED", nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )


class CreativeConcept(Base):
    __tablename__ = "creative_concepts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(
        ForeignKey("content_projects.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    rank: Mapped[int] = mapped_column(Integer, nullable=False)
    selected: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    concept_payload: Mapped[dict] = mapped_column(
        JSONType, default=dict, nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )


class Script(Base):
    __tablename__ = "scripts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(
        ForeignKey("content_projects.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    concept_id: Mapped[int | None] = mapped_column(
        ForeignKey("creative_concepts.id", ondelete="SET NULL"), nullable=True
    )
    version: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    format_type: Mapped[str] = mapped_column(String(40), nullable=False)
    storyboard_json: Mapped[dict] = mapped_column(
        JSONType, default=dict, nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )


class ProductionJob(Base):
    __tablename__ = "production_jobs"
    __table_args__ = (
        Index("ix_production_jobs_status_next_attempt", "status", "next_attempt_at"),
        Index("ix_production_jobs_lease_expires", "lease_expires_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int | None] = mapped_column(
        ForeignKey("content_projects.id", ondelete="CASCADE"),
        index=True,
        nullable=True,
    )
    campaign_id: Mapped[int | None] = mapped_column(
        ForeignKey("campaigns.id", ondelete="CASCADE"),
        index=True,
        nullable=True,
    )
    job_type: Mapped[str] = mapped_column(String(64), nullable=False)
    idempotency_key: Mapped[str] = mapped_column(
        String(160), unique=True, nullable=False
    )
    status: Mapped[JobStatus] = mapped_column(
        SAEnum(JobStatus, native_enum=False),
        default=JobStatus.QUEUED,
        nullable=False,
    )
    payload: Mapped[dict] = mapped_column(JSONType, default=dict, nullable=False)
    result: Mapped[dict] = mapped_column(JSONType, default=dict, nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    worker_id: Mapped[str | None] = mapped_column(String(120), nullable=True)
    lease_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    heartbeat_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    attempt_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    max_attempts: Mapped[int] = mapped_column(Integer, default=3, nullable=False)
    next_attempt_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )


class JobLog(Base):
    __tablename__ = "job_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    job_id: Mapped[int] = mapped_column(
        ForeignKey("production_jobs.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    level: Mapped[str] = mapped_column(String(16), default="INFO", nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    details: Mapped[dict] = mapped_column(JSONType, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )


class APIUsageLedger(Base):
    __tablename__ = "api_usage_ledger"
    __table_args__ = (
        Index("ix_usage_created_dispatch", "created_at", "dispatch_state"),
        Index("ix_usage_project_category", "project_id", "request_category"),
        Index("ix_usage_provider_created", "provider_name", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    request_uuid: Mapped[str] = mapped_column(
        String(64), unique=True, nullable=False
    )
    provider_name: Mapped[str] = mapped_column(String(64), nullable=False)
    service_type: Mapped[str] = mapped_column(String(32), default="LLM", nullable=False)
    requested_model_id: Mapped[str] = mapped_column(String(160), nullable=False)
    returned_model_id: Mapped[str | None] = mapped_column(String(160), nullable=True)
    billing_classification: Mapped[BillingClassification] = mapped_column(
        SAEnum(BillingClassification, native_enum=False), nullable=False
    )
    request_category: Mapped[RequestCategory] = mapped_column(
        SAEnum(RequestCategory, native_enum=False), nullable=False
    )
    dispatch_state: Mapped[DispatchState] = mapped_column(
        SAEnum(DispatchState, native_enum=False),
        default=DispatchState.DISPATCHED,
        nullable=False,
    )
    reservation_status: Mapped[ReservationStatus] = mapped_column(
        SAEnum(ReservationStatus, native_enum=False),
        default=ReservationStatus.RESERVED,
        nullable=False,
    )
    cost_status: Mapped[CostStatus] = mapped_column(
        SAEnum(CostStatus, native_enum=False),
        default=CostStatus.ESTIMATED,
        nullable=False,
    )
    campaign_id: Mapped[int | None] = mapped_column(
        ForeignKey("campaigns.id", ondelete="SET NULL"), nullable=True
    )
    project_id: Mapped[int | None] = mapped_column(
        ForeignKey("content_projects.id", ondelete="SET NULL"), nullable=True
    )
    job_id: Mapped[int | None] = mapped_column(
        ForeignKey("production_jobs.id", ondelete="SET NULL"), nullable=True
    )
    input_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    cached_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    estimated_cost_usd: Mapped[Decimal] = mapped_column(
        Numeric(12, 6), default=Decimal("0.000000"), nullable=False
    )
    actual_cost_usd: Mapped[Decimal | None] = mapped_column(
        Numeric(12, 6), nullable=True
    )
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    http_status: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error_detail: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )
    reconciled_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


class ProviderEvalRun(Base):
    __tablename__ = "provider_eval_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    provider_name: Mapped[str] = mapped_column(String(64), nullable=False)
    requested_model_id: Mapped[str] = mapped_column(String(160), nullable=False)
    returned_model_id: Mapped[str | None] = mapped_column(String(160), nullable=True)
    task_name: Mapped[str] = mapped_column(String(80), nullable=False)
    json_valid: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    actual_cost_usd: Mapped[Decimal | None] = mapped_column(
        Numeric(12, 6), nullable=True
    )
    owner_quality_score: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    raw_output: Mapped[dict] = mapped_column(JSONType, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )


class GeneratedAsset(Base):
    __tablename__ = "generated_assets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(
        ForeignKey("content_projects.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    asset_type: Mapped[str] = mapped_column(String(40), nullable=False)
    source: Mapped[str] = mapped_column(String(80), nullable=False)
    license_status: Mapped[str] = mapped_column(
        String(80), default="UNVERIFIED_PROVIDER_TERMS", nullable=False
    )
    generation_prompt: Mapped[str | None] = mapped_column(Text, nullable=True)
    intended_use: Mapped[str] = mapped_column(String(120), default="", nullable=False)
    storage_path: Mapped[str] = mapped_column(String(500), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )


class RenderedMedia(Base):
    __tablename__ = "rendered_media"
    __table_args__ = (
        UniqueConstraint(
            "project_id", "render_key", name="uq_rendered_media_project_key"
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(
        ForeignKey("content_projects.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    render_key: Mapped[str] = mapped_column(String(120), nullable=False)
    media_type: Mapped[str] = mapped_column(
        String(40), default="final_video", nullable=False
    )
    file_path: Mapped[str] = mapped_column(String(500), nullable=False)
    duration_seconds: Mapped[Decimal | None] = mapped_column(
        Numeric(8, 2), nullable=True
    )
    width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    fps: Mapped[Decimal | None] = mapped_column(Numeric(6, 2), nullable=True)
    ffprobe_metadata: Mapped[dict] = mapped_column(
        JSONType, default=dict, nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )


class ComplianceCheck(Base):
    __tablename__ = "compliance_checks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(
        ForeignKey("content_projects.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    requirement_id: Mapped[int | None] = mapped_column(
        ForeignKey("campaign_requirements.id", ondelete="SET NULL"), nullable=True
    )
    check_name: Mapped[str] = mapped_column(String(120), nullable=False)
    mandatory: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    status: Mapped[ComplianceStatus] = mapped_column(
        SAEnum(ComplianceStatus, native_enum=False), nullable=False
    )
    evidence: Mapped[str] = mapped_column(Text, default="", nullable=False)
    checked_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )


class PublishingPackage(Base):
    __tablename__ = "publishing_packages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(
        ForeignKey("content_projects.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
    )
    output_dir: Mapped[str] = mapped_column(String(500), nullable=False)
    recommended_caption: Mapped[str] = mapped_column(Text, default="", nullable=False)
    alternative_caption: Mapped[str] = mapped_column(Text, default="", nullable=False)
    short_caption: Mapped[str | None] = mapped_column(Text, nullable=True)
    hashtags_json: Mapped[dict] = mapped_column(
        JSONType, default=dict, nullable=False
    )
    upload_instructions_md: Mapped[str] = mapped_column(
        Text, default="", nullable=False
    )
    deliverables_json: Mapped[dict] = mapped_column(
        JSONType, default=dict, nullable=False
    )
    delivery_blocked: Mapped[bool] = mapped_column(
        Boolean, default=True, nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )


class PublishedPost(Base):
    __tablename__ = "published_posts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    campaign_id: Mapped[int] = mapped_column(
        ForeignKey("campaigns.id", ondelete="CASCADE"), index=True, nullable=False
    )
    project_id: Mapped[int] = mapped_column(
        ForeignKey("content_projects.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    tiktok_url: Mapped[str] = mapped_column(String(500), nullable=False)
    published_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    approval_status: Mapped[str | None] = mapped_column(String(64), nullable=True)
    earnings_usd: Mapped[Decimal | None] = mapped_column(Numeric(10, 2), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )


class AnalyticsSnapshot(Base):
    __tablename__ = "analytics_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    published_post_id: Mapped[int] = mapped_column(
        ForeignKey("published_posts.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    views: Mapped[int | None] = mapped_column(Integer, nullable=True)
    likes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    comments: Mapped[int | None] = mapped_column(Integer, nullable=True)
    shares: Mapped[int | None] = mapped_column(Integer, nullable=True)
    saves: Mapped[int | None] = mapped_column(Integer, nullable=True)
    avg_watch_time_seconds: Mapped[Decimal | None] = mapped_column(
        Numeric(8, 2), nullable=True
    )
    total_play_time_seconds: Mapped[int | None] = mapped_column(Integer, nullable=True)
    watched_full_pct: Mapped[Decimal | None] = mapped_column(
        Numeric(5, 2), nullable=True
    )
    new_followers: Mapped[int | None] = mapped_column(Integer, nullable=True)
    profile_views: Mapped[int | None] = mapped_column(Integer, nullable=True)
    extra_metrics: Mapped[dict] = mapped_column(
        JSONType, default=dict, nullable=False
    )
    captured_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )


class PerformanceInsight(Base):
    __tablename__ = "performance_insights"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    campaign_id: Mapped[int | None] = mapped_column(
        ForeignKey("campaigns.id", ondelete="SET NULL"), nullable=True
    )
    observed_facts: Mapped[list] = mapped_column(
        JSONType, default=list, nullable=False
    )
    correlations: Mapped[list] = mapped_column(JSONType, default=list, nullable=False)
    hypotheses: Mapped[list] = mapped_column(JSONType, default=list, nullable=False)
    recommendations: Mapped[list] = mapped_column(
        JSONType, default=list, nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )
