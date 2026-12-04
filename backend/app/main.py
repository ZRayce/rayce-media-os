from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from app.api.v1.health import (
    HealthResponse,
    build_health_payload,
    router as health_router,
)
from app.config import Settings, configure_logging, get_settings
from app.db.session import build_engine, build_session_factory


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        engine = build_engine(
            resolved_settings.database_url.get_secret_value()
        )
        app.state.settings = resolved_settings
        app.state.engine = engine
        app.state.session_factory = build_session_factory(engine)
        try:
            yield
        finally:
            engine.dispose()

    app = FastAPI(
        title="RAYCE MEDIA OS",
        version="0.2.0",
        lifespan=lifespan,
    )
    app.include_router(health_router)

    @app.get("/health", response_model=HealthResponse, tags=["health"])
    def get_health_root(request: Request) -> HealthResponse:
        return build_health_payload(request)

    return app


def get_asgi_app() -> FastAPI:
    return create_app()
