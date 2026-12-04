from __future__ import annotations

import logging
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL, make_url
from sqlalchemy.exc import ArgumentError

PLACEHOLDER_SECRET = "replace-with-local-random-hex"
ROOT_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: Literal["development", "test", "production"] = "development"
    app_host: str = "127.0.0.1"
    app_port: int = Field(default=8000, ge=1, le=65535)
    memory_profile: Literal["8gb", "16gb"] = "8gb"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    database_url: SecretStr = Field(...)
    app_secret_key: SecretStr = SecretStr(PLACEHOLDER_SECRET)

    allow_paid_apis: bool = False
    allow_paid_fallback: bool = False
    max_daily_usd: Decimal = Field(default=Decimal("0.00"), ge=Decimal("0.00"))
    max_monthly_usd: Decimal = Field(default=Decimal("0.00"), ge=Decimal("0.00"))
    max_estimated_usd_per_project: Decimal = Field(
        default=Decimal("0.00"),
        ge=Decimal("0.00"),
    )
    max_tokens_per_project: int = Field(default=120_000, ge=1)

    max_llm_calls_per_post: int = Field(default=4, ge=1)
    max_llm_requests_per_day: int = Field(default=30, ge=1)
    max_llm_requests_per_minute: int = Field(default=10, ge=1)
    max_llm_concurrent_requests: int = Field(default=1, ge=1)
    llm_timeout_seconds: int = Field(default=45, ge=5, le=300)

    default_llm_provider: str = "openrouter"

    openrouter_enabled: bool = True
    openrouter_api_key: SecretStr = SecretStr("")
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = "openrouter/free"

    deepseek_enabled: bool = False
    deepseek_api_key: SecretStr = SecretStr("")
    deepseek_base_url: str = "https://api.deepseek.com/v1"
    deepseek_model: str = "deepseek-flash"

    groq_enabled: bool = False
    groq_api_key: SecretStr = SecretStr("")
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_model: str = "openai/gpt-oss-20b"

    anthropic_enabled: bool = False
    anthropic_api_key: SecretStr = SecretStr("")
    anthropic_base_url: str = "https://api.anthropic.com/v1"
    anthropic_model: str = "claude-haiku-5-5"

    gemini_enabled: bool = False
    gemini_api_key: SecretStr = SecretStr("")
    gemini_model: str = ""

    aux_web_search_enabled: bool = False
    aux_external_file_parsing_enabled: bool = False
    aux_paid_tools_enabled: bool = False
    aux_metered_integrations_enabled: bool = False
    ai_image_gen_enabled: bool = False
    ai_video_gen_enabled: bool = False

    worker_poll_interval_seconds: int = Field(default=3, ge=1)
    worker_lease_seconds: int = Field(default=120, ge=30)
    worker_heartbeat_seconds: int = Field(default=30, ge=5)

    ffmpeg_threads: int = Field(default=2, ge=1, le=8)
    default_render_width: int = Field(default=1080, ge=360)
    default_render_height: int = Field(default=1920, ge=640)
    default_render_fps: int = Field(default=30, ge=15, le=60)
    default_render_preset: str = "veryfast"
    storage_backend: Literal["local", "s3"] = "local"
    data_dir: Path = Path("./data")
    output_dir: Path = Path("./output")

    @model_validator(mode="after")
    def validate_security_and_runtime_invariants(self) -> Settings:
        db_url = self.database_url.get_secret_value().strip()
        if not db_url:
            raise ValueError("DATABASE_URL must not be empty.")

        try:
            parsed_url: URL = make_url(db_url)
        except ArgumentError as exc:
            raise ValueError("DATABASE_URL must be a valid SQLAlchemy URL.") from exc

        if self.app_env != "test":
            if (
                parsed_url.drivername != "postgresql+psycopg"
                or not parsed_url.host
                or not parsed_url.database
                or not parsed_url.host.endswith(".neon.tech")
                or parsed_url.query.get("sslmode") != "require"
            ):
                raise ValueError(
                    "Non-test environments require a Neon PostgreSQL URL using "
                    "'postgresql+psycopg://' with a database name and sslmode=require."
                )

        secret = self.app_secret_key.get_secret_value().strip()
        if self.app_env == "production" and (
            secret == PLACEHOLDER_SECRET or len(secret) < 32
        ):
            raise ValueError(
                "APP_SECRET_KEY must be replaced with a random secret of at least "
                "32 characters in production."
            )

        if self.worker_heartbeat_seconds >= self.worker_lease_seconds:
            raise ValueError(
                "WORKER_HEARTBEAT_SECONDS must be strictly less than "
                "WORKER_LEASE_SECONDS."
            )

        return self

    def secret_values(self) -> list[str]:
        candidates = (
            self.database_url.get_secret_value(),
            self.app_secret_key.get_secret_value(),
            self.openrouter_api_key.get_secret_value(),
            self.deepseek_api_key.get_secret_value(),
            self.groq_api_key.get_secret_value(),
            self.anthropic_api_key.get_secret_value(),
            self.gemini_api_key.get_secret_value(),
        )
        return [
            value
            for value in candidates
            if value and value != PLACEHOLDER_SECRET
        ]


class SecretRedactingFilter(logging.Filter):
    """Redacts configured keys, secrets, and database URLs from log messages."""

    def __init__(self, settings: Settings) -> None:
        super().__init__()
        self._secrets = tuple(
            sorted(settings.secret_values(), key=len, reverse=True)
        )

    def _redact(self, value: str) -> str:
        for secret in self._secrets:
            value = value.replace(secret, "[REDACTED]")
        return value

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        redacted = self._redact(message)
        if redacted != message:
            record.msg = redacted
            record.args = ()
        if record.exc_text:
            record.exc_text = self._redact(record.exc_text)
        if record.stack_info:
            record.stack_info = self._redact(record.stack_info)
        return True


def configure_logging(settings: Settings) -> None:
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, settings.log_level))
    redactor = SecretRedactingFilter(settings)
    for handler in root_logger.handlers:
        handler.addFilter(redactor)
    root_logger.addFilter(redactor)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()  # pyright: ignore[reportCallIssue]  # Reads environment sources.
