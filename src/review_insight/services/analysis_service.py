"""Analyze one review, then persist it (SPEC §6): the use case behind POST /v1/analyze.

The model runs first and the database is written only for an accepted answer, in one
transaction (review, analysis, aspects): a rejected or missing answer stores nothing.

The service knows neither Gemini nor Langfuse: it gets an `analyze` function
(`analyze_traced(analyzer, langfuse)` in the app, a fake in tests). It commits explicitly,
before the response is built, so a failed commit is an error and never hides behind a 200.
"""

import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession

from review_insight.db import repositories as repo
from review_insight.domain.schemas import AnalysisResult
from review_insight.llm.analyzer import Analysis

# text -> (analysis, Langfuse trace id or None)
AnalyzeFn = Callable[[str], Awaitable[tuple[Analysis, str | None]]]


@dataclass(frozen=True, slots=True)
class AnalyzeOutcome:
    review_id: uuid.UUID
    result: AnalysisResult
    model: str  # the model that served the stored answer (the fallback, if it was used)
    prompt_version: int
    cached: bool  # always False until the exact-match cache (T14)
    latency_ms: int  # this request's model time, summed over attempts
    trace_id: str | None  # this request's Langfuse trace


class AnalysisService:
    def __init__(
        self, *, analyze: AnalyzeFn, prompt_name: str, prompt_version: int, fewshot: str
    ) -> None:
        self._analyze = analyze
        self._prompt_name = prompt_name
        self._prompt_version = prompt_version
        self._fewshot = fewshot

    async def analyze(
        self, session: AsyncSession, *, text: str, source: str, product_id: str | None = None
    ) -> AnalyzeOutcome:
        analysis, trace_id = await self._analyze(text)
        # Raises InvalidLLMOutput (502) for a rejected answer, before anything is written.
        result = analysis.unwrap()

        review = await repo.get_or_create_review(
            session, text=text, source=source, product_id=product_id
        )
        stored = await repo.save_analysis(
            session,
            review_id=review.id,
            result=result,
            model=analysis.model,
            prompt_name=self._prompt_name,
            prompt_version=self._prompt_version,
            fewshot=self._fewshot,
            usage=analysis.usage,
            cost_usd=analysis.cost_usd,
            latency_ms=analysis.latency_ms,
            langfuse_trace_id=trace_id,
        )
        await session.commit()

        return AnalyzeOutcome(
            review_id=review.id,
            # The answer is what is stored: if an identical request saved first, its answer
            # wins, so the API agrees with the database (and with /insights).
            result=AnalysisResult.model_validate(stored.result),
            model=stored.model,
            prompt_version=stored.prompt_version,
            cached=False,
            # These describe this request: the time this caller waited, and the trace of
            # the call that just happened (X-Trace-ID must lead to it).
            latency_ms=round(analysis.latency_ms),
            trace_id=trace_id,
        )
