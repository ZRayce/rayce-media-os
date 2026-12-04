from __future__ import annotations

from fastapi import APIRouter, Request
from pydantic import BaseModel

from app.config import Settings
from app.db.session import check_database_connection

router = APIRouter(prefix="/api/v1", tags=["health"])


class HealthResponse(BaseModel):
    status: str
    app_env: str
    memory_profile: str
    database: str
    paid_apis_allowed: bool


def build_health_payload(request: Request) -> HealthResponse:
    settings: Settings = request.app.state.settings
    database_ok = check_database_connection(request.app.state.engine)
    return HealthResponse(
        status="ok" if database_ok else "degraded",
        app_env=settings.app_env,
        memory_profile=settings.memory_profile,
        database="connected" if database_ok else "unreachable",
        paid_apis_allowed=settings.allow_paid_apis,
    )


@router.get("/health", response_model=HealthResponse)
def get_health_v1(request: Request) -> HealthResponse:
    return build_health_payload(request)
