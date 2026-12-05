"""Composition root for the analysis pipeline: Settings -> a ready AnalysisService.

All the wiring lives here and runs once, at startup:
- prompt: the one Langfuse serves under PROMPT_LABEL, or the local YAML; it must match
  FEWSHOT_STRATEGY (a zero-shot prompt for "none", a few-shot one otherwise);
- examples (T13b): static or dynamic few-shot over the pool loaded from the database. A
  dynamic selection that cannot be made (embedding API failed, too slow) degrades to the
  static examples, so the request is still answered;
- model call: FallbackCall(Traced(Retry(primary)), Traced(Retry(fallback))), so each model
  retries its own transient errors before the fallback takes over, and every real call is
  a Langfuse generation;
- one Langfuse span per review (`analyze_traced`), whose id becomes X-Trace-ID.
"""

import asyncio
import logging
from collections.abc import Callable
from pathlib import Path

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langfuse import Langfuse

from review_insight.config import Settings
from review_insight.db.repositories import FewshotPool
from review_insight.llm.analyzer import (
    Analysis,
    ModelCall,
    ReviewAnalyzer,
    build_gemini_call,
)
from review_insight.llm.fewshot import (
    EMBEDDING_TASK_TYPE,
    DynamicFewShot,
    FewShotUnavailable,
    QueryEmbedder,
    StaticFewShot,
)
from review_insight.llm.pricing import PriceTable, load_price_table
from review_insight.llm.prompts import PromptBundle, PromptRegistry, load_prompt_by_label
from review_insight.llm.resilience import FallbackCall, RetryingCall
from review_insight.observability.langfuse import TracedCall, analyze_traced
from review_insight.services.analysis_service import AnalysisService, AnalyzeFn

logger = logging.getLogger(__name__)

PROMPT_NAME = "analyze_review"
# Served when Langfuse is off or unreachable, matching the strategy.
LOCAL_ZERO_SHOT_PROMPT = Path("prompts/analyze_v2.yaml")
LOCAL_FEW_SHOT_PROMPT = Path("prompts/analyze_v3.yaml")
# The query embedding only picks examples: past this budget, static examples are used.
QUERY_EMBEDDING_TIMEOUT_S = 5.0

MakeCall = Callable[..., ModelCall]  # build_gemini_call(*, model, api_key, timeout_s)


def load_served_prompt(settings: Settings, *, registry: PromptRegistry | None) -> PromptBundle:
    """The prompt under PROMPT_LABEL; it must take examples exactly when a strategy is set."""
    few_shot = settings.fewshot_strategy != "none"
    prompt = load_prompt_by_label(
        PROMPT_NAME,
        label=settings.prompt_label,
        registry=registry,
        fallback=LOCAL_FEW_SHOT_PROMPT if few_shot else LOCAL_ZERO_SHOT_PROMPT,
    )
    if prompt.uses_examples != few_shot:
        kind = "few-shot" if prompt.uses_examples else "zero-shot"
        raise ValueError(
            f"PROMPT_LABEL={settings.prompt_label} serves {prompt.ref}, a {kind} prompt, but "
            f"FEWSHOT_STRATEGY={settings.fewshot_strategy}: point the label at a matching "
            "prompt version, or change the strategy"
        )
    return prompt


def build_model_call(
    settings: Settings,
    *,
    langfuse: Langfuse | None,
    prices: PriceTable | None = None,
    make_call: MakeCall = build_gemini_call,
) -> ModelCall:
    api_key = settings.require_google_api_key()

    def one(model: str) -> ModelCall:
        call: ModelCall = RetryingCall(
            make_call(model=model, api_key=api_key, timeout_s=settings.llm_timeout_s)
        )
        if langfuse is not None:
            # Outside the retry: one generation per logical call, as in the evals.
            call = TracedCall(call, langfuse=langfuse, prices=prices or load_price_table())
        return call

    return FallbackCall(one(settings.primary_model), one(settings.fallback_model))


class _TimeBoxedEmbedder:
    """A query embedder that gives up after `timeout_s` (raised as TimeoutError)."""

    def __init__(self, inner: QueryEmbedder, *, timeout_s: float) -> None:
        self._inner = inner
        self._timeout_s = timeout_s

    async def aembed_query(self, text: str) -> list[float]:
        return await asyncio.wait_for(self._inner.aembed_query(text), timeout=self._timeout_s)


def build_query_embedder(settings: Settings) -> QueryEmbedder:
    """Gemini embeddings with the same model and task type as the pool's vectors."""
    return GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.require_google_api_key(),
        task_type=EMBEDDING_TASK_TYPE,
    )


def build_analyze(
    settings: Settings,
    *,
    langfuse: Langfuse | None,
    pool: FewshotPool | None,
    prompt: PromptBundle | None = None,
    embedder: QueryEmbedder | None = None,
    make_call: MakeCall = build_gemini_call,
    prices: PriceTable | None = None,
    embed_timeout_s: float = QUERY_EMBEDDING_TIMEOUT_S,
) -> AnalyzeFn:
    """text -> (analysis, trace id), with the configured prompt, examples and models."""
    prices = prices or load_price_table()
    prompt = prompt or load_served_prompt(settings, registry=langfuse)
    call = build_model_call(settings, langfuse=langfuse, prices=prices, make_call=make_call)

    def traced(analyzer: ReviewAnalyzer) -> AnalyzeFn:
        async def analyze(text: str) -> tuple[Analysis, str | None]:
            return await analyze_traced(analyzer, text, langfuse=langfuse)

        return analyze

    strategy = settings.fewshot_strategy
    if strategy == "none":
        return traced(ReviewAnalyzer(call=call, prompt=prompt, prices=prices))

    if pool is None:
        raise ValueError(
            f"FEWSHOT_STRATEGY={strategy} needs the few-shot pool, but it is empty: fill it "
            "with `uv run python scripts/upload_fewshot_pool.py`"
        )
    static = traced(
        ReviewAnalyzer(
            call=call,
            prompt=prompt,
            prices=prices,
            fewshot=StaticFewShot(pool.reviews, indices=settings.fewshot_static_indices),
        )
    )
    if strategy == "static":
        return static

    query_embedder = _TimeBoxedEmbedder(
        embedder or build_query_embedder(settings), timeout_s=embed_timeout_s
    )
    dynamic = traced(
        ReviewAnalyzer(
            call=call,
            prompt=prompt,
            prices=prices,
            fewshot=DynamicFewShot(
                pool.reviews, index=pool.index, embedder=query_embedder, k=settings.fewshot_k
            ),
        )
    )

    async def dynamic_or_static(text: str) -> tuple[Analysis, str | None]:
        try:
            return await dynamic(text)
        except FewShotUnavailable as exc:
            # Transient (API error, timeout): answer with the static examples instead. The
            # answer is stored as "static" and is not reused for dynamic cache lookups.
            logger.warning("dynamic few-shot unavailable (%s): using static examples", exc)
            return await static(text)

    return dynamic_or_static


def build_analysis_service(
    settings: Settings,
    *,
    langfuse: Langfuse | None,
    pool: FewshotPool | None,
    make_call: MakeCall = build_gemini_call,
) -> AnalysisService:
    prompt = load_served_prompt(settings, registry=langfuse)
    return AnalysisService(
        analyze=build_analyze(
            settings, langfuse=langfuse, pool=pool, prompt=prompt, make_call=make_call
        ),
        prompt_name=prompt.name,
        prompt_version=prompt.version,
        fewshot=settings.fewshot_strategy,
        cache_model=settings.primary_model,
    )
