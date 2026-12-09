"""GET /v1/insights (SPEC §5, T16): aggregates over a date range, computed in SQL.

Each review counts once, with its latest analysis; days are Vietnamese calendar days
(Asia/Ho_Chi_Minh), `from` and `to` both inclusive, at most 366 days (db/queries.py).
"""

from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy.ext.asyncio import AsyncSession

from review_insight.api.deps import get_session, require_api_key
from review_insight.api.errors import ErrorEnvelope
from review_insight.api.ratelimit import RATE_LIMITED_RESPONSE, rate_limit
from review_insight.db import queries
from review_insight.domain.enums import Aspect, Urgency

MAX_RANGE_DAYS = 366  # a leap year; keeps the daily series bounded (366 x 10 rows)

# Authentication first, then the key's rate limit (rate_limit depends on require_api_key;
# FastAPI runs each dependency once per request).
router = APIRouter(
    prefix="/v1",
    tags=["insights"],
    dependencies=[Depends(require_api_key), Depends(rate_limit)],
    responses=RATE_LIMITED_RESPONSE,
)


class InsightsQuery(BaseModel):
    # Unknown parameters are an error: a misspelt filter must not return unfiltered numbers.
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    # `from` is a Python keyword: the field is `start`, the query parameter `from`.
    start: date = Field(alias="from", description="First day, inclusive (Vietnamese day).")
    end: date = Field(alias="to", description="Last day, inclusive.")
    product_id: str | None = Field(default=None, min_length=1, max_length=100)
    top: int = Field(default=5, ge=1, le=len(Aspect), description="Top negative aspects.")

    @model_validator(mode="after")
    def _bounded_range(self) -> "InsightsQuery":
        days = (self.end - self.start).days + 1
        if days < 1:
            raise ValueError("`to` must not be before `from`")
        if days > MAX_RANGE_DAYS:
            raise ValueError(f"the range must be at most {MAX_RANGE_DAYS} days")
        return self


class AspectNegatives(BaseModel):
    aspect: Aspect
    negative: int
    mentions: int


class DailyAspectOut(BaseModel):
    date: date
    aspect: Aspect
    mentions: int
    negative: int
    negative_share: float = Field(description="negative / mentions, 4 decimals.")


class InsightsResponse(BaseModel):
    # Built by field name, written as `from` / `to` in the JSON, like the query.
    start: date = Field(serialization_alias="from")
    end: date = Field(serialization_alias="to")
    product_id: str | None
    timezone: str
    reviews: int = Field(description="Reviews received in the range that have an analysis.")
    urgency: dict[Urgency, int]
    top_negative_aspects: list[AspectNegatives]
    daily: list[DailyAspectOut] = Field(description="Days and aspects with a mention only.")


_ERRORS: dict[int | str, dict[str, object]] = {
    401: {"model": ErrorEnvelope, "description": "Missing or invalid X-API-Key."},
    422: {"model": ErrorEnvelope, "description": "Invalid parameters or range."},
}


@router.get(
    "/insights",
    response_model=InsightsResponse,
    responses=_ERRORS,
)
async def get_insights(
    params: Annotated[InsightsQuery, Query()],
    session: Annotated[AsyncSession, Depends(get_session)],
) -> InsightsResponse:
    """Urgency counts, top negative aspects and the daily negative share per aspect."""
    result = await queries.insights(
        session, start=params.start, end=params.end, product_id=params.product_id, top=params.top
    )
    return InsightsResponse(
        start=params.start,
        end=params.end,
        product_id=params.product_id,
        timezone=queries.TIMEZONE,
        reviews=result.reviews,
        urgency={Urgency(level): count for level, count in result.urgency.items()},
        top_negative_aspects=[
            AspectNegatives(aspect=Aspect(row.aspect), negative=row.negative, mentions=row.mentions)
            for row in result.top_negative
        ],
        daily=[
            DailyAspectOut(
                date=row.day,
                aspect=Aspect(row.aspect),
                mentions=row.mentions,
                negative=row.negative,
                negative_share=row.negative_share,
            )
            for row in result.daily
        ],
    )
