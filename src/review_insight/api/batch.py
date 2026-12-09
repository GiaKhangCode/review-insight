"""Batch endpoints (SPEC §5, T15): submit up to 1,000 reviews, poll the job, page the results.

POST answers 202 at once with the job's URL (async request-reply); the reviews are analysed
in the background by `BatchService`. Each item is validated exactly like a POST /v1/analyze
body, and one invalid item rejects the whole batch before anything is stored.
"""

import uuid
from datetime import datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncSession

from review_insight.api.analyze import AnalyzeRequest
from review_insight.api.deps import get_session, require_api_key
from review_insight.api.errors import ApiError, ErrorEnvelope
from review_insight.api.ratelimit import RATE_LIMITED_RESPONSE, rate_limit
from review_insight.db import repositories as repo
from review_insight.db.models import BatchJob, JobStatus
from review_insight.domain.enums import Route, Urgency
from review_insight.domain.schemas import AnalysisResult, AspectSentiment
from review_insight.services.batch_service import BatchInput, BatchService

MAX_BATCH_ITEMS = 1000  # SPEC §2
MAX_PAGE_SIZE = 1000  # a whole job fits in one page

# Authentication first, then the key's rate limit (rate_limit depends on require_api_key;
# FastAPI runs each dependency once per request).
router = APIRouter(
    prefix="/v1",
    tags=["batch"],
    dependencies=[Depends(require_api_key), Depends(rate_limit)],
    responses=RATE_LIMITED_RESPONSE,
)


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[AnalyzeRequest] = Field(min_length=1, max_length=MAX_BATCH_ITEMS)


class BatchAccepted(BaseModel):
    job_id: uuid.UUID


class BatchStatus(BaseModel):
    job_id: uuid.UUID
    status: JobStatus
    total: int
    succeeded: int
    failed: int
    created_at: datetime
    finished_at: datetime | None
    results_url: str | None = Field(description="Set once the job has ended.")


class BatchItemAnalysis(BaseModel):
    review_id: uuid.UUID
    aspects: list[AspectSentiment]
    urgency: Urgency
    route_to: Route
    model: str = Field(description="Model that produced the stored answer.")
    prompt_version: int


class BatchItemOut(BaseModel):
    position: int = Field(description="Index of the review in the submitted items.")
    status: Literal["succeeded", "failed", "pending"]
    result: BatchItemAnalysis | None
    error_code: str | None = Field(description="Same codes as the error envelope.")


class BatchResults(BaseModel):
    job_id: uuid.UUID
    total: int
    offset: int
    limit: int
    next_offset: int | None = Field(description="Offset of the next page; null on the last.")
    items: list[BatchItemOut]


def _errors(*statuses: int) -> dict[int | str, dict[str, object]]:
    descriptions = {
        401: "Missing or invalid X-API-Key.",
        404: "Unknown job.",
        422: "Invalid input: one invalid item rejects the whole batch.",
        503: "No model is configured.",
    }
    return {s: {"model": ErrorEnvelope, "description": descriptions[s]} for s in statuses}


def _job_url(job_id: uuid.UUID) -> str:
    return f"{router.prefix}/batch/{job_id}"


async def _job_or_404(session: AsyncSession, job_id: uuid.UUID) -> BatchJob:
    job = await repo.get_batch_job(session, job_id)
    if job is None:
        raise ApiError(404, "not_found", "No batch job with this id.")
    return job


@router.post(
    "/batch", status_code=202, response_model=BatchAccepted, responses=_errors(401, 422, 503)
)
async def submit_batch(body: BatchRequest, request: Request, response: Response) -> BatchAccepted:
    """Queue reviews for analysis; poll the job URL in the Location header."""
    service: BatchService | None = request.app.state.batch_service
    if service is None:  # no model configured: every item would fail
        raise ApiError(503, "llm_unavailable", "The analysis service is not configured.")

    job_id = await service.submit(
        [BatchInput(text=i.text, source=i.source, product_id=i.product_id) for i in body.items]
    )
    response.headers["Location"] = _job_url(job_id)
    return BatchAccepted(job_id=job_id)


@router.get("/batch/{job_id}", response_model=BatchStatus, responses=_errors(401, 404, 422))
async def get_batch(
    job_id: uuid.UUID, session: Annotated[AsyncSession, Depends(get_session)]
) -> BatchStatus:
    """Status and counts of a job."""
    job = await _job_or_404(session, job_id)
    ended = job.status in {JobStatus.COMPLETED, JobStatus.FAILED}
    return BatchStatus(
        job_id=job.id,
        status=JobStatus(job.status),
        total=job.total,
        succeeded=job.succeeded,
        failed=job.failed,
        created_at=job.created_at,
        finished_at=job.finished_at,
        results_url=f"{_job_url(job.id)}/results" if ended else None,
    )


def _item(result: repo.BatchItemResult) -> BatchItemOut:
    if result.analysis is not None:
        stored = AnalysisResult.model_validate(result.analysis.result)
        analysis = BatchItemAnalysis(
            review_id=result.analysis.review_id,
            aspects=list(stored.aspects),
            urgency=stored.urgency,
            route_to=stored.route_to,
            model=result.analysis.model,
            prompt_version=result.analysis.prompt_version,
        )
        return BatchItemOut(
            position=result.position, status="succeeded", result=analysis, error_code=None
        )
    status: Literal["failed", "pending"] = "failed" if result.error_code else "pending"
    return BatchItemOut(
        position=result.position, status=status, result=None, error_code=result.error_code
    )


@router.get(
    "/batch/{job_id}/results", response_model=BatchResults, responses=_errors(401, 404, 422)
)
async def get_batch_results(
    job_id: uuid.UUID,
    session: Annotated[AsyncSession, Depends(get_session)],
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE_SIZE)] = 100,
) -> BatchResults:
    """One page of results, in the order the reviews were submitted."""
    job = await _job_or_404(session, job_id)
    page = await repo.list_batch_results(session, job_id, offset=offset, limit=limit)
    return BatchResults(
        job_id=job.id,
        total=job.total,
        offset=offset,
        limit=limit,
        next_offset=offset + limit if offset + limit < job.total else None,
        items=[_item(result) for result in page],
    )
