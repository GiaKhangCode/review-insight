"""Probes for the orchestrator (Azure Container Apps). No API key: SPEC §5.

- /healthz, liveness: the process is up. Checks nothing else, so a database outage does
  not get every container restarted (a restart would not fix the database).
- /readyz, readiness: this instance can serve requests, i.e. the database answers. When it
  does not, the load balancer stops routing traffic here until it does.
"""

import asyncio
import logging
from typing import Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from review_insight import __version__
from review_insight.api.errors import ApiError
from review_insight.config import AppEnv, Settings

logger = logging.getLogger(__name__)

# A probe must answer fast: a hung connection attempt is reported as not ready.
READINESS_TIMEOUT_S = 3.0

router = APIRouter(tags=["ops"])


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str
    env: AppEnv


class ReadinessResponse(BaseModel):
    status: Literal["ready"]
    checks: dict[str, Literal["ok"]]


@router.get("/healthz", response_model=HealthResponse)
async def healthz(request: Request) -> HealthResponse:
    """Liveness probe: the process is up. Deliberately checks nothing else."""
    settings: Settings = request.app.state.settings
    return HealthResponse(status="ok", version=__version__, env=settings.app_env)


async def _ping(engine: AsyncEngine) -> None:
    async with engine.connect() as conn:
        await conn.execute(text("SELECT 1"))


@router.get(
    "/readyz",
    response_model=ReadinessResponse,
    responses={503: {"description": "Not ready: the database does not answer."}},
)
async def readyz(request: Request) -> ReadinessResponse:
    """Readiness probe: the database answers `SELECT 1` within a few seconds."""
    engine: AsyncEngine = request.app.state.engine
    try:
        await asyncio.wait_for(_ping(engine), timeout=READINESS_TIMEOUT_S)
    except Exception as exc:  # any failure means "not ready"; the reason goes to the logs
        # The exception type only: driver messages can include the host or the user.
        logger.warning("database not ready: %s", type(exc).__name__)
        raise ApiError(503, "not_ready", "The database is not reachable.") from exc
    return ReadinessResponse(status="ready", checks={"database": "ok"})
