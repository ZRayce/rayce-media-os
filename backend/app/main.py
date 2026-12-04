"""FastAPI application factory.

Run with: uvicorn app.main:create_app --factory --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.v1.health import LivenessResponse, router as health_router
from app.config import Settings, configure_logging, get_settings
from app.db.session import build_engine, build_session_factory
from app.services.budget_guard import BudgetGuard, LLMGateway


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        engine = build_engine(
            resolved_settings.database_url.get_secret_value()
        )
        gateway: LLMGateway | None = None
        try:
            app.state.settings = resolved_settings
            app.state.engine = engine
            app.state.session_factory = build_session_factory(engine)
            budget_guard = BudgetGuard(
                app.state.session_factory,
                resolved_settings,
            )
            gateway = LLMGateway(budget_guard)
            app.state.llm_gateway = gateway
            budget_guard.startup_check()
            yield
        finally:
            if gateway is not None:
                gateway.close()
            engine.dispose()

    app = FastAPI(
        title="RAYCE MEDIA OS",
        version="0.2.0",
        lifespan=lifespan,
    )
    app.include_router(health_router)

    @app.get("/health", response_model=LivenessResponse, tags=["health"])
    def get_health_root() -> LivenessResponse:
        return LivenessResponse()

    return app
