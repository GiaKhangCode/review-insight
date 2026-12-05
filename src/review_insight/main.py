"""FastAPI application factory.

Run locally:
    uv run uvicorn review_insight.main:create_app --factory --reload
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from review_insight import __version__
from review_insight.api import analyze, health
from review_insight.api.errors import ErrorEnvelope, install_error_handlers
from review_insight.api.middleware import RequestIdMiddleware
from review_insight.config import Settings, get_settings
from review_insight.db.session import build_engine, build_session_factory
from review_insight.observability.logging_config import configure_logging
from review_insight.services.analysis_service import AnalysisService

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None, *, analysis_service: AnalysisService | None = None
) -> FastAPI:
    """Build a fully configured app. Tests pass their own Settings (and a service with a fake
    model); production reads the env."""
    settings = settings or get_settings()
    configure_logging(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # The engine opens no connection here: an unreachable database must not stop the
        # app from starting. /readyz reports it instead.
        engine = build_engine(settings.database_url)
        app.state.engine = engine
        app.state.session_factory = build_session_factory(engine)
        app.state.analysis_service = analysis_service
        logger.info("app starting", extra={"version": __version__, "env": settings.app_env})
        try:
            yield
        finally:
            await engine.dispose()  # close pooled connections cleanly
            logger.info("app stopped")

    app = FastAPI(
        title="ReviewInsight API",
        version=__version__,
        summary="Aspect-based sentiment, urgency and routing for Vietnamese reviews.",
        lifespan=lifespan,
        # Every error has this shape (SPEC section 5); documented once for all routes.
        responses={"default": {"model": ErrorEnvelope, "description": "Error"}},
    )
    app.state.settings = settings  # read by dependencies and probes (api/deps.py)

    install_error_handlers(app)
    app.add_middleware(RequestIdMiddleware)
    app.include_router(health.router)
    app.include_router(analyze.router)
    return app
