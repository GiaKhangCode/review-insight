"""Fakes shared by the analysis tests: an Analysis builder and fake analyze functions."""

import asyncio

from review_insight.domain.enums import Aspect, Route, Sentiment, Urgency
from review_insight.domain.schemas import AnalysisResult, AspectSentiment
from review_insight.llm.analyzer import Analysis
from review_insight.llm.pricing import TokenUsage

TEXT = "Máy đẹp, pin trâu nhưng shop giao chậm"
RESULT = AnalysisResult(
    aspects=[
        AspectSentiment(aspect=Aspect.DESIGN, sentiment=Sentiment.POSITIVE, evidence="Máy đẹp"),
        AspectSentiment(
            aspect=Aspect.SER_ACC, sentiment=Sentiment.NEGATIVE, evidence="shop giao chậm"
        ),
    ],
    urgency=Urgency.MEDIUM,
    route_to=Route.CUSTOMER_SERVICE,
)


def make_analysis(
    result: AnalysisResult | None = RESULT, *, model: str = "gemini-3.1-flash-lite"
) -> Analysis:
    return Analysis(
        result=result,
        failure=None if result is not None else "schema",
        first_failure=None if result is not None else "schema",
        attempts=1 if result is not None else 2,
        error=None if result is not None else "duplicate aspect(s): BATTERY",
        model=model,
        prompt_ref="analyze_review@v2",
        usage=TokenUsage(input_tokens=812, output_tokens=95),
        cost_usd=0.000345,
        latency_ms=840.4,
        cached=False,
        evidence_total=0 if result is None else len(result.aspects),
        evidence_ungrounded=0,
    )


class FakeAnalyze:
    """Stands in for analyze_traced(analyzer, langfuse): no model, no Langfuse."""

    def __init__(self, *outcomes: Analysis | Exception, trace_id: str | None = "trace-1") -> None:
        self.outcomes = list(outcomes)
        self.trace_id = trace_id
        self.texts: list[str] = []

    async def __call__(self, text: str) -> tuple[Analysis, str | None]:
        self.texts.append(text)
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome, self.trace_id


class ScriptedAnalyze:
    """A fake model: the outcome depends on the text, so concurrent items stay predictable.

    Records how many calls run at once. With `gate`, every call waits until it is set.
    """

    def __init__(
        self,
        failures: dict[str, Exception] | None = None,
        *,
        gate: asyncio.Event | None = None,
    ) -> None:
        self.failures = failures or {}
        self.gate = gate
        self.in_flight = 0
        self.max_in_flight = 0
        self.started = 0
        self.calls: asyncio.Queue[str] = asyncio.Queue()  # each text, when its call starts

    async def __call__(self, text: str) -> tuple[Analysis, str | None]:
        self.started += 1
        self.calls.put_nowait(text)
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            if self.gate is not None:
                await self.gate.wait()
            if text in self.failures:
                raise self.failures[text]
            return make_analysis(), "trace-1"
        finally:
            self.in_flight -= 1


def distinct_texts(n: int) -> list[str]:
    # Distinct texts, so every item is a cache miss and reaches the model.
    return [f"{TEXT} (#{i})" for i in range(n)]
