"""Fakes shared by the analysis tests: an Analysis builder and a fake analyze function."""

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
