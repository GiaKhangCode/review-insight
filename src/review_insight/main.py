"""FastAPI application factory.

Run locally:
    uv run uvicorn review_insight.main:create_app --factory --reload
"""

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from langfuse import Langfuse
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from review_insight import __version__
from review_insight.api import analyze, batch, health, insights
from review_insight.api.errors import ErrorEnvelope, install_error_handlers
from review_insight.api.middleware import RequestIdMiddleware
from review_insight.api.ratelimit import TokenBucketLimiter
from review_insight.config import Settings, get_settings
from review_insight.db import repositories as repo
from review_insight.db.repositories import FewshotPool
from review_insight.db.session import build_engine, build_session_factory
from review_insight.observability.langfuse import build_langfuse
from review_insight.observability.logging_config import configure_logging
from review_insight.services.analysis_service import AnalysisService
from review_insight.services.batch_service import BatchService
from review_insight.services.factory import build_analysis_service

logger = logging.getLogger(__name__)


async def _load_pool(
    settings: Settings, factory: async_sessionmaker[AsyncSession]
) -> FewshotPool | None:
    """The few-shot pool, loaded before the app serves (T13b). Raises if the DB is down."""
    started = time.perf_counter()
    async with factory() as session:
        pool = await repo.load_fewshot_pool(session, model=settings.embedding_model)
    if pool is not None:
        logger.info(
            "few-shot pool loaded: %d examples in %.1f s",
            len(pool.reviews),
            time.perf_counter() - started,
        )
    return pool


async def _real_analysis_service(
    settings: Settings, langfuse: Langfuse | None, factory: async_sessionmaker[AsyncSession]
) -> AnalysisService | None:
    """The Gemini pipeline, or None without GOOGLE_API_KEY (local dev: /v1/analyze is 503).

    Production cannot get here without a key: Settings refuses to start then. Raises at
    startup if the prompt does not match FEWSHOT_STRATEGY or a needed pool is empty.
    """
    if settings.google_api_key is None:
        logger.warning("GOOGLE_API_KEY is not set: POST /v1/analyze will answer 503")
        return None
    pool = None if settings.fewshot_strategy == "none" else await _load_pool(settings, factory)
    return build_analysis_service(settings, langfuse=langfuse, pool=pool)


async def _batch_service(
    settings: Settings,
    analysis: AnalysisService | None,
    factory: async_sessionmaker[AsyncSession],
) -> BatchService | None:
    """Batch jobs on top of the analysis service (None without one: POST /v1/batch is 503).

    Fails the jobs a previous process left unfinished. A database that does not answer is
    logged, not fatal: like /readyz, the app still starts, and the next start retries.
    """
    if analysis is None:
        return None
    service = BatchService(
        analysis=analysis, session_factory=factory, concurrency=settings.batch_concurrency
    )
    try:
        await service.recover()
    except Exception:
        logger.exception("could not fail the interrupted batch jobs")
    return service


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
        # None when LANGFUSE_* keys are unset: no tracing, local prompts.
        langfuse = build_langfuse(settings)
        app.state.analysis_service = analysis_service or await _real_analysis_service(
            settings, langfuse, app.state.session_factory
        )
        app.state.batch_service = await _batch_service(
            settings, app.state.analysis_service, app.state.session_factory
        )
        logger.info("app starting", extra={"version": __version__, "env": settings.app_env})
        try:
            yield
        finally:
            if app.state.batch_service is not None:
                await app.state.batch_service.shutdown()  # before the engine it writes with
            await engine.dispose()  # close pooled connections cleanly
            if langfuse is not None:
                langfuse.shutdown()  # flush buffered traces before the process exits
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
    # One limiter per app: its buckets live as long as the process (api/ratelimit.py).
    app.state.rate_limiter = TokenBucketLimiter(per_minute=settings.rate_limit_per_minute)

    install_error_handlers(app)
    app.add_middleware(RequestIdMiddleware)
    if settings.cors_origins:
        # Added last, so it is the outermost middleware: error responses (401, 429) get
        # CORS headers too, otherwise the browser hides their body from the frontend.
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.cors_origins),
            allow_methods=["GET", "POST"],  # what the API uses; OPTIONS is implied
            allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"],
            # Browsers hide non-standard response headers unless they are listed here.
            expose_headers=["Location", "Retry-After", "X-Request-ID", "X-Trace-ID"],
            allow_credentials=False,  # the key travels in a header, never in a cookie
            max_age=600,  # browsers may cache a preflight for 10 minutes
        )
    app.include_router(health.router)
    app.include_router(analyze.router)
    app.include_router(batch.router)
    app.include_router(insights.router)
    return app
