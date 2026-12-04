"""Add Phase 3 provider and billing safety persistence.

Revision ID: 0002
Revises: 0001
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

json_type = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def _create_postgresql_immutability_triggers() -> None:
    op.execute(
        """
        CREATE FUNCTION prevent_llm_audit_mutation()
        RETURNS trigger
        LANGUAGE plpgsql
        AS $$
        BEGIN
            RAISE EXCEPTION 'LLM audit records are append-only'
                USING ERRCODE = '23001';
        END;
        $$
        """
    )
    for table_name in ("llm_usage_ledger", "llm_ledger_adjustments"):
        op.execute(
            f"""
            CREATE TRIGGER trg_{table_name}_immutable
            BEFORE UPDATE OR DELETE ON {table_name}
            FOR EACH ROW EXECUTE FUNCTION prevent_llm_audit_mutation()
            """
        )


def _create_sqlite_immutability_triggers() -> None:
    for table_name in ("llm_usage_ledger", "llm_ledger_adjustments"):
        op.execute(
            f"""
            CREATE TRIGGER trg_{table_name}_immutable_update
            BEFORE UPDATE ON {table_name}
            BEGIN
                SELECT RAISE(ABORT, 'LLM audit records are append-only');
            END
            """
        )
        op.execute(
            f"""
            CREATE TRIGGER trg_{table_name}_immutable_delete
            BEFORE DELETE ON {table_name}
            BEGIN
                SELECT RAISE(ABORT, 'LLM audit records are append-only');
            END
            """
        )


def upgrade() -> None:
    bind = op.get_bind()
    invalid_settings_rows = bind.execute(
        sa.text("SELECT COUNT(*) FROM users_settings WHERE id != 1")
    ).scalar_one()
    if invalid_settings_rows:
        raise RuntimeError(
            "Cannot add users_settings singleton constraint: "
            "existing rows have id values other than 1."
        )

    dialect_name = bind.dialect.name
    with op.batch_alter_table(
        "users_settings",
        recreate="always" if dialect_name == "sqlite" else "auto",
    ) as batch_op:
        batch_op.create_check_constraint(
            "ck_users_settings_singleton_id",
            "id = 1",
        )

    op.create_table(
        "llm_budget_locks",
        sa.Column("lock_key", sa.String(length=64), nullable=False),
        sa.Column("cooldown_until", sa.DateTime(timezone=True), nullable=True),
        sa.Column("circuit_broken_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("circuit_broken_reason", sa.Text(), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("lock_key"),
    )
    op.execute(
        sa.text(
            "INSERT INTO llm_budget_locks "
            "(lock_key, updated_at) VALUES ('global_llm', CURRENT_TIMESTAMP)"
        )
    )

    op.create_table(
        "llm_budget_reservations",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("request_id", sa.String(length=64), nullable=False),
        sa.Column("payload_hash", sa.String(length=64), nullable=False),
        sa.Column("project_id", sa.Integer(), nullable=True),
        sa.Column("provider_name", sa.String(length=64), nullable=False),
        sa.Column("requested_model_id", sa.String(length=160), nullable=False),
        sa.Column("request_category", sa.String(length=40), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column(
            "reserved_cost_usd",
            sa.Numeric(precision=12, scale=6),
            nullable=False,
        ),
        sa.Column("reserved_tokens", sa.Integer(), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("reconciliation_reason", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "status IN ('RESERVED', 'NEEDS_RECONCILIATION', 'SETTLED', 'RELEASED')",
            name="ck_llm_budget_reservations_status",
        ),
        sa.CheckConstraint(
            "reserved_tokens >= 0",
            name="ck_llm_res_reserved_tokens",
        ),
        sa.ForeignKeyConstraint(
            ["project_id"],
            ["content_projects.id"],
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("request_id", name="uq_llm_res_request_id"),
    )
    op.create_index(
        "ix_llm_res_status_expires",
        "llm_budget_reservations",
        ["status", "expires_at"],
    )
    op.create_index(
        "ix_llm_res_created_status",
        "llm_budget_reservations",
        ["created_at", "status"],
    )
    op.create_index(
        "ix_llm_res_project_category",
        "llm_budget_reservations",
        ["project_id", "request_category"],
    )

    op.create_table(
        "llm_request_attempts",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("reservation_id", sa.Integer(), nullable=False),
        sa.Column("attempt_number", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column(
            "submitted_to_provider_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("http_status", sa.Integer(), nullable=True),
        sa.Column("latency_ms", sa.Integer(), nullable=True),
        sa.Column("normalized_error_code", sa.String(length=64), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "status IN ('RESERVED', 'SUBMITTED_TO_PROVIDER', 'SUCCEEDED', "
            "'FAILED_BEFORE_SUBMISSION', 'UNKNOWN_EXECUTION_OUTCOME', "
            "'RECOVERED_EXPIRED')",
            name="ck_llm_request_attempts_status",
        ),
        sa.CheckConstraint("attempt_number >= 1", name="ck_llm_attempt_number"),
        sa.ForeignKeyConstraint(
            ["reservation_id"],
            ["llm_budget_reservations.id"],
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "reservation_id",
            "attempt_number",
            name="uq_llm_attempt_res_num",
        ),
    )
    op.create_index(
        "ix_llm_attempts_created_status",
        "llm_request_attempts",
        ["created_at", "status"],
    )
    op.create_index(
        "ix_llm_attempts_submitted_at",
        "llm_request_attempts",
        ["submitted_to_provider_at"],
    )

    op.create_table(
        "llm_usage_ledger",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("request_id", sa.String(length=64), nullable=False),
        sa.Column("reservation_id", sa.Integer(), nullable=True),
        sa.Column("project_id", sa.Integer(), nullable=True),
        sa.Column("provider_name", sa.String(length=64), nullable=False),
        sa.Column("requested_model_id", sa.String(length=160), nullable=False),
        sa.Column("actual_model_id", sa.String(length=160), nullable=True),
        sa.Column("request_category", sa.String(length=40), nullable=False),
        sa.Column("decision", sa.String(length=16), nullable=False),
        sa.Column("outcome_status", sa.String(length=32), nullable=False),
        sa.Column("input_tokens", sa.Integer(), nullable=True),
        sa.Column("output_tokens", sa.Integer(), nullable=True),
        sa.Column("cached_tokens", sa.Integer(), nullable=True),
        sa.Column("total_tokens", sa.Integer(), nullable=True),
        sa.Column(
            "estimated_cost_usd",
            sa.Numeric(precision=12, scale=6),
            nullable=False,
        ),
        sa.Column(
            "actual_cost_usd",
            sa.Numeric(precision=12, scale=6),
            nullable=True,
        ),
        sa.Column("cost_status", sa.String(length=24), nullable=False),
        sa.Column("pricing_evidence", json_type, nullable=False),
        sa.Column("raw_usage_evidence", json_type, nullable=False),
        sa.Column("retry_count", sa.Integer(), nullable=False),
        sa.Column("failure_reason", sa.Text(), nullable=True),
        sa.Column("recorded_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "decision IN ('PERMITTED', 'DENIED')",
            name="ck_llm_usage_ledger_decision",
        ),
        sa.CheckConstraint(
            "outcome_status IN ('REJECTED_BEFORE_RESERVATION', 'SETTLED', "
            "'RELEASED_PRE_DISPATCH', 'NEEDS_RECONCILIATION')",
            name="ck_llm_usage_ledger_outcome",
        ),
        sa.CheckConstraint(
            "cost_status IN ('VERIFIED_ZERO', 'ESTIMATED', 'UNKNOWN', "
            "'UNEXPECTED_CHARGE')",
            name="ck_llm_usage_ledger_cost_status",
        ),
        sa.ForeignKeyConstraint(
            ["reservation_id"],
            ["llm_budget_reservations.id"],
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["project_id"],
            ["content_projects.id"],
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "reservation_id",
            name="uq_llm_ledger_reservation_id",
        ),
    )
    op.create_index(
        "ix_llm_ledger_recorded_decision",
        "llm_usage_ledger",
        ["recorded_at", "decision"],
    )
    op.create_index(
        "ix_llm_ledger_project_id",
        "llm_usage_ledger",
        ["project_id"],
    )
    op.create_index(
        "ix_llm_ledger_request_id",
        "llm_usage_ledger",
        ["request_id"],
    )

    op.create_table(
        "llm_ledger_adjustments",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("ledger_id", sa.Integer(), nullable=False),
        sa.Column("reservation_id", sa.Integer(), nullable=False),
        sa.Column("operator_id", sa.String(length=120), nullable=False),
        sa.Column("resolution_action", sa.String(length=32), nullable=False),
        sa.Column(
            "cost_delta_usd",
            sa.Numeric(precision=12, scale=6),
            nullable=False,
        ),
        sa.Column("resolved_cost_status", sa.String(length=24), nullable=False),
        sa.Column("token_delta", sa.Integer(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "resolution_action IN ('CONFIRM_SETTLED', 'CONFIRM_RELEASED')",
            name="ck_llm_ledger_adjustments_action",
        ),
        sa.CheckConstraint(
            "resolved_cost_status IN ('VERIFIED_ZERO', 'ESTIMATED', "
            "'UNEXPECTED_CHARGE')",
            name="ck_llm_ledger_adjustments_cost_status",
        ),
        sa.ForeignKeyConstraint(
            ["ledger_id"],
            ["llm_usage_ledger.id"],
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["reservation_id"],
            ["llm_budget_reservations.id"],
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_llm_adj_ledger_id",
        "llm_ledger_adjustments",
        ["ledger_id"],
    )
    op.create_index(
        "ix_llm_adj_reservation_id",
        "llm_ledger_adjustments",
        ["reservation_id"],
    )

    if dialect_name == "postgresql":
        _create_postgresql_immutability_triggers()
    elif dialect_name == "sqlite":
        _create_sqlite_immutability_triggers()
    else:
        raise RuntimeError(
            f"Unsupported database dialect for Phase 3 migration: {dialect_name}"
        )


def downgrade() -> None:
    bind = op.get_bind()
    dialect_name = bind.dialect.name

    if dialect_name == "postgresql":
        for table_name in ("llm_usage_ledger", "llm_ledger_adjustments"):
            op.execute(
                f"DROP TRIGGER trg_{table_name}_immutable ON {table_name}"
            )
        op.execute("DROP FUNCTION prevent_llm_audit_mutation()")
    elif dialect_name == "sqlite":
        for table_name in ("llm_usage_ledger", "llm_ledger_adjustments"):
            op.execute(f"DROP TRIGGER trg_{table_name}_immutable_update")
            op.execute(f"DROP TRIGGER trg_{table_name}_immutable_delete")

    op.drop_table("llm_ledger_adjustments")
    op.drop_index(
        "ix_llm_ledger_request_id",
        table_name="llm_usage_ledger",
    )
    op.drop_index(
        "ix_llm_ledger_project_id",
        table_name="llm_usage_ledger",
    )
    op.drop_index(
        "ix_llm_ledger_recorded_decision",
        table_name="llm_usage_ledger",
    )
    op.drop_table("llm_usage_ledger")
    op.drop_index(
        "ix_llm_attempts_submitted_at",
        table_name="llm_request_attempts",
    )
    op.drop_index(
        "ix_llm_attempts_created_status",
        table_name="llm_request_attempts",
    )
    op.drop_table("llm_request_attempts")
    op.drop_index(
        "ix_llm_res_project_category",
        table_name="llm_budget_reservations",
    )
    op.drop_index(
        "ix_llm_res_created_status",
        table_name="llm_budget_reservations",
    )
    op.drop_index(
        "ix_llm_res_status_expires",
        table_name="llm_budget_reservations",
    )
    op.drop_table("llm_budget_reservations")
    op.drop_table("llm_budget_locks")

    with op.batch_alter_table(
        "users_settings",
        recreate="always" if dialect_name == "sqlite" else "auto",
    ) as batch_op:
        batch_op.drop_constraint(
            "ck_users_settings_singleton_id",
            type_="check",
        )
