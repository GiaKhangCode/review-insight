"""Composition root for the analysis pipeline: Settings -> a ready AnalysisService.

All the wiring lives here and runs once, at startup:
- prompt: the one Langfuse serves under PROMPT_LABEL, or the local zero-shot YAML;
- model call: FallbackCall(Traced(Retry(primary)), Traced(Retry(fallback))), so each model
  retries its own transient errors before the fallback takes over, and every real call is
  a Langfuse generation;
- one Langfuse span per review (`analyze_traced`), whose id becomes X-Trace-ID.
"""

from collections.abc import Callable
from pathlib import Path

from langfuse import Langfuse

from review_insight.config import Settings
from review_insight.llm.analyzer import (
    Analysis,
    ModelCall,
    ReviewAnalyzer,
    build_gemini_call,
)
from review_insight.llm.pricing import PriceTable, load_price_table
from review_insight.llm.prompts import PromptBundle, PromptRegistry, load_prompt_by_label
from review_insight.llm.resilience import FallbackCall, RetryingCall
from review_insight.observability.langfuse import TracedCall, analyze_traced
from review_insight.services.analysis_service import AnalysisService

PROMPT_NAME = "analyze_review"
# Served when Langfuse is off or unreachable. Zero-shot, like FEWSHOT_STRATEGY=none.
LOCAL_ZERO_SHOT_PROMPT = Path("prompts/analyze_v2.yaml")

MakeCall = Callable[..., ModelCall]  # build_gemini_call(*, model, api_key, timeout_s)


def load_served_prompt(settings: Settings, *, registry: PromptRegistry | None) -> PromptBundle:
    """The prompt under PROMPT_LABEL; refuses a few-shot prompt (FEWSHOT_STRATEGY=none)."""
    prompt = load_prompt_by_label(
        PROMPT_NAME,
        label=settings.prompt_label,
        registry=registry,
        fallback=LOCAL_ZERO_SHOT_PROMPT,
    )
    if prompt.uses_examples:
        raise ValueError(
            f"PROMPT_LABEL={settings.prompt_label} serves {prompt.ref}, a few-shot prompt, but "
            f"FEWSHOT_STRATEGY={settings.fewshot_strategy}: point the label at a zero-shot "
            "prompt version"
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


def build_analysis_service(
    settings: Settings, *, langfuse: Langfuse | None, make_call: MakeCall = build_gemini_call
) -> AnalysisService:
    prices = load_price_table()
    prompt = load_served_prompt(settings, registry=langfuse)
    analyzer = ReviewAnalyzer(
        call=build_model_call(settings, langfuse=langfuse, prices=prices, make_call=make_call),
        prompt=prompt,
        prices=prices,
    )

    async def analyze(text: str) -> tuple[Analysis, str | None]:
        return await analyze_traced(analyzer, text, langfuse=langfuse)

    return AnalysisService(
        analyze=analyze,
        prompt_name=prompt.name,
        prompt_version=prompt.version,
        fewshot=settings.fewshot_strategy,
        cache_model=settings.primary_model,
    )
