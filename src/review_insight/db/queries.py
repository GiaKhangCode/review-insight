"""Read-only aggregates for GET /v1/insights (SPEC §5, T16), computed in SQL.

Rules (decided 2026-12-09):
- Each review counts once, with its latest analysis: a review can have several (another
  model, prompt version or few-shot strategy), and counting all of them would count it twice.
- A day is a Vietnamese calendar day (Asia/Ho_Chi_Minh), `start` and `end` both inclusive.
- The date is when the review was received (`reviews.created_at`), not when it was analysed.

The range is applied as `created_at >= <start 00:00 VN> AND created_at < <day after end
00:00 VN>`: a range on the indexed column itself, so Postgres can use the index. Postgres
does the time-zone arithmetic with its own time-zone database.
"""

from dataclasses import dataclass
from datetime import date, datetime, timedelta

from sqlalchemy import CTE, ColumnElement, Date, DateTime, Numeric, cast, func, literal, select
from sqlalchemy.dialects.postgresql import distinct_on
from sqlalchemy.ext.asyncio import AsyncSession

from review_insight.db.models import Analysis, AnalysisAspect, Review
from review_insight.domain.enums import Sentiment, Urgency

TIMEZONE = "Asia/Ho_Chi_Minh"


@dataclass(frozen=True, slots=True)
class AspectCount:
    aspect: str
    negative: int
    mentions: int


@dataclass(frozen=True, slots=True)
class DailyAspect:
    day: date
    aspect: str
    mentions: int
    negative: int
    negative_share: float  # negative / mentions, rounded to 4 decimals


@dataclass(frozen=True, slots=True)
class Insights:
    reviews: int  # reviews received in the range that have an analysis
    urgency: dict[str, int]  # every urgency level, zeros included
    top_negative: list[AspectCount]
    daily: list[DailyAspect]


def _local_midnight(day: date) -> ColumnElement[datetime]:
    """00:00 of `day` in Vietnam, as a timestamptz: `timestamp AT TIME ZONE 'Asia/...'`."""
    return func.timezone(TIMEZONE, cast(literal(day), DateTime), type_=DateTime(timezone=True))


def _latest_analyses(start: date, end: date, product_id: str | None) -> CTE:
    """One row per review received in the range: its latest analysis."""
    query = (
        select(
            Analysis.id.label("analysis_id"),
            Analysis.urgency,
            Review.created_at.label("received"),
        )
        .join(Review, Review.id == Analysis.review_id)
        .where(
            Review.created_at >= _local_midnight(start),
            Review.created_at < _local_midnight(end + timedelta(days=1)),
        )
        # DISTINCT ON keeps the first row of each review in this order: the newest analysis
        # (id breaks a tie, so the choice never depends on the plan).
        .ext(distinct_on(Analysis.review_id))
        .order_by(Analysis.review_id, Analysis.created_at.desc(), Analysis.id.desc())
    )
    if product_id is not None:
        query = query.where(Review.product_id == product_id)
    return query.cte("latest")


async def insights(
    session: AsyncSession, *, start: date, end: date, product_id: str | None, top: int
) -> Insights:
    latest = _latest_analyses(start, end, product_id)

    urgency_rows = await session.execute(
        select(latest.c.urgency, func.count()).group_by(latest.c.urgency)
    )
    by_urgency: dict[str, int] = {level: count for level, count in urgency_rows}
    urgency = {level.value: by_urgency.get(level.value, 0) for level in Urgency}

    negative = func.count().filter(AnalysisAspect.sentiment == Sentiment.NEGATIVE.value)
    mentions = func.count()
    aspects = select(AnalysisAspect.aspect).join(
        latest, latest.c.analysis_id == AnalysisAspect.analysis_id
    )

    top_rows = await session.execute(
        aspects.add_columns(negative, mentions)
        .group_by(AnalysisAspect.aspect)
        .having(negative > 0)
        .order_by(negative.desc(), AnalysisAspect.aspect)  # ties by name: a stable order
        .limit(top)
    )

    # `timestamptz AT TIME ZONE 'Asia/...'` is the Vietnamese wall-clock time; its date is
    # the Vietnamese day.
    day = cast(func.timezone(TIMEZONE, latest.c.received), Date)
    share = func.round(cast(negative, Numeric) / mentions, 4)
    daily_rows = await session.execute(
        aspects.add_columns(day, mentions, negative, share)
        .group_by(day, AnalysisAspect.aspect)
        .order_by(day, AnalysisAspect.aspect)
    )

    return Insights(
        reviews=sum(urgency.values()),
        urgency=urgency,
        top_negative=[
            AspectCount(aspect=aspect, negative=neg, mentions=total)
            for aspect, neg, total in top_rows
        ],
        daily=[
            DailyAspect(
                day=row_day,
                aspect=aspect,
                mentions=total,
                negative=neg,
                negative_share=float(row_share),
            )
            for aspect, row_day, total, neg, row_share in daily_rows
        ],
    )
