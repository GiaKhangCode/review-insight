"""evals/error_cases.py: the wrong answers of a run, with their text, for error analysis (T20).

Two guarantees: it never calls the API (every answer is replayed from evals/.cache/), and it
only writes under data/ (git-ignored), because the cases quote UIT-ViSFD text.
"""

from collections.abc import Sequence
from pathlib import Path

import pytest
from langchain_core.messages import BaseMessage, HumanMessage

from evals.error_cases import (
    CacheMiss,
    aspect_errors,
    cache_only_call,
    cache_only_embedder,
    check_private_path,
    render_aspect_case,
    render_gold_case,
)
from evals.gold_eval import GoldItem
from evals.model_cache import DiskCachedCall, DiskCachedEmbedder
from review_insight.domain.enums import Aspect, Route, Sentiment, Urgency
from review_insight.domain.schemas import AnalysisResult
from review_insight.llm.analyzer import RawCall
from review_insight.llm.pricing import TokenUsage

A, S = Aspect, Sentiment


# --- What went wrong ---------------------------------------------------------------------


def test_aspect_errors_separate_missed_invented_and_wrong_sentiment() -> None:
    gold = frozenset({(A.BATTERY, S.NEGATIVE), (A.CAMERA, S.POSITIVE), (A.PRICE, S.NEUTRAL)})
    pred = frozenset({(A.BATTERY, S.POSITIVE), (A.CAMERA, S.POSITIVE), (A.DESIGN, S.POSITIVE)})

    errors = aspect_errors(gold, pred)

    assert errors.missed == [(A.PRICE, S.NEUTRAL)]
    assert errors.invented == [(A.DESIGN, S.POSITIVE)]
    assert errors.wrong_sentiment == [(A.BATTERY, S.NEGATIVE, S.POSITIVE)]  # gold, then pred
    assert not errors.none


def test_a_perfect_answer_has_no_errors() -> None:
    pairs = frozenset({(A.BATTERY, S.POSITIVE)})

    assert aspect_errors(pairs, pairs).none


# --- Cache only --------------------------------------------------------------------------


class CountingCall:
    def __init__(self) -> None:
        self.calls = 0

    async def __call__(self, messages: Sequence[BaseMessage]) -> RawCall:
        self.calls += 1
        return RawCall(
            model="m",
            output=AnalysisResult(aspects=[], urgency=Urgency.LOW, route_to=Route.NONE),
            error=None,
            usage=TokenUsage(input_tokens=1, output_tokens=1),
            latency_ms=900.0,
        )


async def test_a_cached_answer_is_replayed(tmp_path: Path) -> None:
    messages = [HumanMessage(content="pin trâu")]
    await DiskCachedCall(CountingCall(), cache_dir=tmp_path, model="m")(messages)  # paid once

    raw = await cache_only_call(model="m", cache_dir=tmp_path)(messages)

    assert raw.cached and raw.latency_ms == 900.0


async def test_an_answer_missing_from_the_cache_is_never_requested(tmp_path: Path) -> None:
    with pytest.raises(CacheMiss, match="not in the cache"):
        await cache_only_call(model="m", cache_dir=tmp_path)([HumanMessage(content="new")])


async def test_a_query_embedding_missing_from_the_cache_is_never_requested(
    tmp_path: Path,
) -> None:
    class Embedder:
        async def aembed_query(self, text: str) -> list[float]:
            return [0.6, 0.8]

    await DiskCachedEmbedder(Embedder(), cache_dir=tmp_path, model="e")("pin trâu")
    embedder = cache_only_embedder(model="e", cache_dir=tmp_path)

    assert await embedder.aembed_query("pin trâu") == [0.6, 0.8]
    with pytest.raises(CacheMiss):
        await embedder.aembed_query("pin yếu")


# --- Where the cases may be written ------------------------------------------------------


def test_cases_may_be_written_under_data(tmp_path: Path) -> None:
    data = tmp_path / "data"

    assert check_private_path(data / "error_cases" / "x.md", data_dir=data) is None


@pytest.mark.parametrize("target", ["evals/x.md", "x.md", "data/../evals/x.md"])
def test_cases_are_never_written_where_git_could_track_them(tmp_path: Path, target: str) -> None:
    # They quote UIT-ViSFD text, which must not be redistributed.
    with pytest.raises(ValueError, match="under data/"):
        check_private_path(tmp_path / target, data_dir=tmp_path / "data")


# --- Rendering ---------------------------------------------------------------------------


def test_an_aspect_case_shows_the_text_the_labels_and_the_errors() -> None:
    gold = frozenset({(A.BATTERY, S.NEGATIVE)})
    pred = frozenset({(A.BATTERY, S.POSITIVE), (A.DESIGN, S.POSITIVE)})

    case = render_aspect_case(
        "test-7",
        n_star=2,
        text="Pin yếu nhưng máy đẹp",
        gold=gold,
        pred=pred,
        evidence={A.BATTERY: "Pin yếu", A.DESIGN: "máy đẹp"},
        failure=None,
    )

    assert case.startswith("### test-7 (2 stars)")
    assert "Pin yếu nhưng máy đẹp" in case
    assert "wrong sentiment: BATTERY negative -> positive" in case
    assert "invented: DESIGN positive" in case
    assert 'DESIGN positive: "máy đẹp"' in case  # the evidence the model quoted


def test_a_rejected_answer_says_why() -> None:
    case = render_aspect_case(
        "test-9", n_star=1, text="x", gold=frozenset({(A.PRICE, S.NEGATIVE)}),
        pred=frozenset(), evidence={}, failure="ungrounded",
    )  # fmt: skip

    assert "rejected (ungrounded)" in case
    assert "missed: PRICE negative" in case


def test_a_gold_case_shows_urgency_and_route_gold_then_predicted() -> None:
    item = GoldItem("test-61", "visfd", None, "Mic hỏng sau 3 ngày", Urgency.HIGH, Route.PRODUCT)

    case = render_gold_case(item, urgency=Urgency.MEDIUM, route_to=Route.CUSTOMER_SERVICE)

    assert case.startswith("### test-61 (visfd)")
    assert "urgency: high -> medium" in case
    assert "route_to: product -> customer_service" in case
    assert "Mic hỏng sau 3 ngày" in case
