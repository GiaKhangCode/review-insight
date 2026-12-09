"""Analyze one review, then persist it (SPEC §6): the use case behind POST /v1/analyze.

The model runs first and the database is written only for an accepted answer, in one
transaction (review, analysis, aspects): a rejected or missing answer stores nothing.

Exact-match cache (T14): a review already answered by the primary model with the same
prompt version and few-shot strategy is answered from storage, without a model call. The key
is the hash of the normalized text. Answers from the fallback model are stored but not
reused: the next identical request tries the primary again.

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
    analysis_id: uuid.UUID  # the stored row: what a batch item points at (T15)
    result: AnalysisResult
    model: str  # the model that served the stored answer (the fallback, if it was used)
    prompt_version: int
    cached: bool  # answered from storage, without a model call
    latency_ms: int  # this request's model time, summed over attempts
    trace_id: str | None  # this request's Langfuse trace


class AnalysisService:
    def __init__(
        self,
        *,
        analyze: AnalyzeFn,
        prompt_name: str,
        prompt_version: int,
        fewshot: str,  # the configured strategy: the cache lookup key
        cache_model: str,  # the primary model: only its answers are served from the cache
    ) -> None:
        self._analyze = analyze
        self._prompt_name = prompt_name
        self._prompt_version = prompt_version
        self._fewshot = fewshot
        self._cache_model = cache_model

    async def analyze(
        self, session: AsyncSession, *, text: str, source: str, product_id: str | None = None
    ) -> AnalyzeOutcome:
        hit = await repo.find_analysis(
            session,
            text_hash=repo.text_hash(text),
            model=self._cache_model,
            prompt_version=self._prompt_version,
            fewshot=self._fewshot,
        )
        if hit is not None:
            # No model call: no model time for this request, and no trace to point at.
            return AnalyzeOutcome(
                review_id=hit.review_id,
                analysis_id=hit.id,
                result=AnalysisResult.model_validate(hit.result),
                model=hit.model,
                prompt_version=hit.prompt_version,
                cached=True,
                latency_ms=0,
                trace_id=None,
            )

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
            # The strategy actually used: "static" when a dynamic selection degraded. Such an
            # answer is then not reused for dynamic lookups (like a fallback model's).
            fewshot=analysis.fewshot or "none",
            usage=analysis.usage,
            cost_usd=analysis.cost_usd,
            latency_ms=analysis.latency_ms,
            langfuse_trace_id=trace_id,
        )
        await session.commit()

        return AnalyzeOutcome(
            review_id=review.id,
            analysis_id=stored.id,  # the row that won, if an identical request saved first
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
