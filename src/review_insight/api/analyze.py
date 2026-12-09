"""POST /v1/analyze (SPEC §5): analyze one review and store the result.

Checks run cheapest first: API key (router dependency), then input validation, and only
then the model call, so neither unauthenticated nor invalid requests spend model quota.
"""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncSession

from review_insight.api.deps import get_session, require_api_key
from review_insight.api.errors import ApiError, ErrorEnvelope
from review_insight.api.ratelimit import RATE_LIMITED_RESPONSE, rate_limit
from review_insight.domain.enums import Route, Urgency
from review_insight.domain.schemas import AspectSentiment
from review_insight.services.analysis_service import AnalysisService

TRACE_ID_HEADER = "X-Trace-ID"
MAX_TEXT_LENGTH = 2000

# Authentication first, then the key's rate limit (rate_limit depends on require_api_key;
# FastAPI runs each dependency once per request).
router = APIRouter(
    prefix="/v1",
    tags=["analysis"],
    dependencies=[Depends(require_api_key), Depends(rate_limit)],
    responses=RATE_LIMITED_RESPONSE,
)


class AnalyzeRequest(BaseModel):
    # Unknown fields are an error (a typo must not be silently ignored); strings are
    # trimmed before the length checks, so "   " is empty.
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    text: str = Field(
        min_length=1,
        max_length=MAX_TEXT_LENGTH,
        description="The review, as the customer wrote it.",
    )
    source: str = Field(
        default="api", min_length=1, max_length=50, description="Channel, e.g. shopee."
    )
    product_id: str | None = Field(default=None, min_length=1, max_length=100)


class AnalyzeMeta(BaseModel):
    model: str = Field(description="Model that produced the answer (the fallback, if used).")
    prompt_version: int
    cached: bool
    latency_ms: int = Field(description="Model time for this request, summed over attempts.")


class AnalyzeResponse(BaseModel):
    review_id: uuid.UUID
    aspects: list[AspectSentiment]
    urgency: Urgency
    route_to: Route
    meta: AnalyzeMeta


_ERRORS: dict[int | str, dict[str, object]] = {
    status: {"model": ErrorEnvelope, "description": description}
    for status, description in (
        (401, "Missing or invalid X-API-Key."),
        (422, "Invalid input."),
        (502, "The model's answer was rejected, even after a repair attempt."),
        (503, "No model answered; retry after the Retry-After delay."),
    )
}


@router.post("/analyze", response_model=AnalyzeResponse, responses=_ERRORS)
async def analyze(
    body: AnalyzeRequest,
    request: Request,
    response: Response,
    session: Annotated[AsyncSession, Depends(get_session)],
) -> AnalyzeResponse:
    """Aspects with sentiment and evidence, urgency and routing for one review."""
    service: AnalysisService | None = request.app.state.analysis_service
    if service is None:  # e.g. local run without GOOGLE_API_KEY
        raise ApiError(503, "llm_unavailable", "The analysis service is not configured.")

    outcome = await service.analyze(
        session, text=body.text, source=body.source, product_id=body.product_id
    )
    if outcome.trace_id is not None:
        response.headers[TRACE_ID_HEADER] = outcome.trace_id
    return AnalyzeResponse(
        review_id=outcome.review_id,
        aspects=list(outcome.result.aspects),
        urgency=outcome.result.urgency,
        route_to=outcome.result.route_to,
        meta=AnalyzeMeta(
            model=outcome.model,
            prompt_version=outcome.prompt_version,
            cached=outcome.cached,
            latency_ms=outcome.latency_ms,
        ),
    )
