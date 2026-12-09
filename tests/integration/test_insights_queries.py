"""Insights aggregates (SPEC §5, T16) on seeded data with known answers, computed in SQL.

Rules decided for T16 (2026-12-09):
- each review counts once, with its latest analysis (a review may have several: another
  model, prompt version or few-shot strategy);
- days are Vietnamese calendar days (Asia/Ho_Chi_Minh), `from` and `to` both inclusive;
- the date is when the review was received (`reviews.created_at`).
"""

import uuid
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from review_insight.db.models import Analysis, AnalysisAspect, Review
from review_insight.db.queries import AspectCount, DailyAspect, Insights, insights

pytestmark = pytest.mark.integration

VN = timedelta(hours=7)  # Asia/Ho_Chi_Minh has no daylight saving time
NOV_1, NOV_2, NOV_20 = date(2026, 11, 1), date(2026, 11, 2), date(2026, 11, 20)


def _vn(day: date, hour: int, minute: int = 0) -> datetime:
    """A Vietnamese wall-clock time, as the UTC instant the database stores."""
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=UTC) - VN


async def _review(
    session: AsyncSession,
    received: datetime,
    *analyses: tuple[str, dict[str, str]],
    product_id: str | None = "ip15",
    analysed: datetime | None = None,
) -> Review:
    """A review received at `received`, with analyses (urgency, {aspect: sentiment}) stored
    one minute apart, oldest first."""
    review = Review(
        id=uuid.uuid4(),  # the Python default applies only at flush
        text=f"review {uuid.uuid4()}",
        text_hash=uuid.uuid4().hex * 2,
        source="test",
        product_id=product_id,
        created_at=received,
    )
    session.add(review)
    for i, (urgency, aspects) in enumerate(analyses):
        analysis = Analysis(
            id=uuid.uuid4(),
            review_id=review.id,
            model="gemini-3.1-flash-lite",
            prompt_name="analyze_review",
            prompt_version=i + 1,  # another prompt version: a second stored analysis
            fewshot="none",
            result={},
            urgency=urgency,
            route_to="none",
            input_tokens=0,
            output_tokens=0,
            cost_usd=Decimal(0),
            latency_ms=0,
            created_at=(analysed or received) + timedelta(minutes=i),
        )
        session.add(analysis)
        for aspect, sentiment in aspects.items():
            session.add(AnalysisAspect(analysis_id=analysis.id, aspect=aspect, sentiment=sentiment))
    await session.flush()
    return review


async def _insights(session: AsyncSession, **overrides: object) -> Insights:
    params: dict[str, object] = {"start": NOV_1, "end": NOV_20, "product_id": None, "top": 5}
    return await insights(session, **{**params, **overrides})  # type: ignore[arg-type]


# --- Urgency counts ----------------------------------------------------------------------


async def test_reviews_are_counted_by_urgency_with_zeros(session: AsyncSession) -> None:
    await _review(session, _vn(NOV_2, 9), ("high", {"BATTERY": "negative"}))
    await _review(session, _vn(NOV_2, 10), ("high", {}))
    await _review(session, _vn(NOV_2, 11), ("low", {"CAMERA": "positive"}))

    result = await _insights(session)

    assert result.reviews == 3
    assert result.urgency == {"low": 1, "medium": 0, "high": 2}


async def test_each_review_counts_once_with_its_latest_analysis(session: AsyncSession) -> None:
    # The older answer said high/negative; the newer one (e.g. after a prompt change) wins.
    await _review(
        session,
        _vn(NOV_2, 9),
        ("high", {"BATTERY": "negative"}),
        ("low", {"BATTERY": "positive"}),
    )

    result = await _insights(session)

    assert result.reviews == 1
    assert result.urgency == {"low": 1, "medium": 0, "high": 0}
    assert result.top_negative == []
    assert result.daily == [
        DailyAspect(day=NOV_2, aspect="BATTERY", mentions=1, negative=0, negative_share=0.0)
    ]


async def test_reviews_without_an_analysis_are_not_counted(session: AsyncSession) -> None:
    await _review(session, _vn(NOV_2, 9))  # stored, never analysed

    result = await _insights(session)

    assert (result.reviews, result.top_negative, result.daily) == (0, [], [])
    assert result.urgency == {"low": 0, "medium": 0, "high": 0}


# --- Date range and product filter -------------------------------------------------------


async def test_the_range_is_inclusive_in_vietnamese_days(session: AsyncSession) -> None:
    # Nov 1 00:10 in Vietnam is still Oct 31 in UTC: inside. Nov 20 23:30 is inside;
    # Nov 21 00:30 in Vietnam is still Nov 20 in UTC: outside.
    await _review(session, _vn(NOV_1, 0, 10), ("low", {}))
    await _review(session, _vn(NOV_20, 23, 30), ("medium", {}))
    await _review(session, _vn(date(2026, 11, 21), 0, 30), ("high", {}))
    await _review(session, _vn(date(2026, 10, 31), 23, 50), ("high", {}))

    result = await _insights(session)

    assert result.urgency == {"low": 1, "medium": 1, "high": 0}


async def test_the_date_is_when_the_review_arrived_not_when_it_was_analysed(
    session: AsyncSession,
) -> None:
    # Received Nov 2, analysed again on Nov 25 (outside the range): still counted on Nov 2.
    await _review(
        session,
        _vn(NOV_2, 9),
        ("high", {"PRICE": "negative"}),
        analysed=_vn(date(2026, 11, 25), 9),
    )

    result = await _insights(session)

    assert result.reviews == 1
    assert [row.day for row in result.daily] == [NOV_2]


async def test_the_product_filter_keeps_only_that_product(session: AsyncSession) -> None:
    await _review(session, _vn(NOV_2, 9), ("high", {}), product_id="ip15")
    await _review(session, _vn(NOV_2, 9), ("low", {}), product_id="s24")
    await _review(session, _vn(NOV_2, 9), ("low", {}), product_id=None)

    assert (await _insights(session, product_id="s24")).urgency == {
        "low": 1,
        "medium": 0,
        "high": 0,
    }
    assert (await _insights(session)).reviews == 3  # no filter: every product, and none


# --- Top negative aspects ----------------------------------------------------------------


async def test_top_negative_aspects_are_ranked_by_negative_mentions(session: AsyncSession) -> None:
    await _review(session, _vn(NOV_2, 9), ("high", {"BATTERY": "negative", "CAMERA": "negative"}))
    await _review(session, _vn(NOV_2, 10), ("high", {"BATTERY": "negative", "PRICE": "negative"}))
    await _review(session, _vn(NOV_2, 11), ("low", {"BATTERY": "positive", "SCREEN": "positive"}))

    result = await _insights(session)

    # BATTERY first (2 negative of 3 mentions); CAMERA and PRICE tie, by name; SCREEN has
    # no negative mention and is left out.
    assert result.top_negative == [
        AspectCount(aspect="BATTERY", negative=2, mentions=3),
        AspectCount(aspect="CAMERA", negative=1, mentions=1),
        AspectCount(aspect="PRICE", negative=1, mentions=1),
    ]


async def test_top_limits_the_ranking(session: AsyncSession) -> None:
    await _review(
        session,
        _vn(NOV_2, 9),
        ("high", {"BATTERY": "negative", "CAMERA": "negative", "PRICE": "negative"}),
    )

    result = await _insights(session, top=2)

    assert [row.aspect for row in result.top_negative] == ["BATTERY", "CAMERA"]


# --- Daily negative share ----------------------------------------------------------------


async def test_daily_rows_give_the_negative_share_per_aspect(session: AsyncSession) -> None:
    await _review(session, _vn(NOV_2, 9), ("high", {"BATTERY": "negative"}))
    await _review(session, _vn(NOV_2, 10), ("low", {"BATTERY": "positive"}))
    await _review(session, _vn(NOV_2, 11), ("low", {"BATTERY": "neutral", "CAMERA": "negative"}))
    # 23:30 in Vietnam on Nov 1 is Nov 1, although it is 16:30 UTC.
    await _review(session, _vn(NOV_1, 23, 30), ("medium", {"BATTERY": "negative"}))

    result = await _insights(session)

    # Sorted by day, then aspect; only days and aspects with a mention appear.
    assert result.daily == [
        DailyAspect(day=NOV_1, aspect="BATTERY", mentions=1, negative=1, negative_share=1.0),
        DailyAspect(day=NOV_2, aspect="BATTERY", mentions=3, negative=1, negative_share=0.3333),
        DailyAspect(day=NOV_2, aspect="CAMERA", mentions=1, negative=1, negative_share=1.0),
    ]


async def test_an_empty_range_has_zeros_and_empty_lists(session: AsyncSession) -> None:
    result = await _insights(session)

    assert result.reviews == 0
    assert result.urgency == {"low": 0, "medium": 0, "high": 0}
    assert (result.top_negative, result.daily) == ([], [])
