"""Building the real analysis pipeline from Settings (composition root). No network calls."""

import asyncio
import logging
import math
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import SecretStr

from review_insight.api.errors import ErrorEnvelope
from review_insight.config import Settings
from review_insight.data.visfd import AspectLabel, GoldReview
from review_insight.db.repositories import FewshotPool
from review_insight.domain.enums import Aspect, Route, Sentiment, Urgency
from review_insight.domain.schemas import AnalysisResult
from review_insight.llm.analyzer import RawCall
from review_insight.llm.fewshot import EmbeddingIndex
from review_insight.llm.pricing import TokenUsage
from review_insight.llm.prompts import load_prompt_spec
from review_insight.main import create_app
from review_insight.services.factory import (
    build_analyze,
    build_model_call,
    load_served_prompt,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
KEY = "test-key-factory-" + "x" * 20
EMPTY = AnalysisResult(aspects=[], urgency=Urgency.LOW, route_to=Route.NONE)


class FakeRegistry:
    """Serves one prompt file as Langfuse would, under any label."""

    def __init__(self, version: int) -> None:
        spec = load_prompt_spec(REPO_ROOT / f"prompts/analyze_v{version}.yaml")
        self.remote = SimpleNamespace(
            prompt=spec.to_langfuse_messages(),
            config={"yaml_version": spec.version, "description": spec.description},
            version=40 + version,
        )
        self.labels: list[object] = []

    def get_prompt(self, name: str, **kwargs: object) -> SimpleNamespace:
        self.labels.append(kwargs.get("label"))
        return self.remote


# --- Prompt ------------------------------------------------------------------------------


def test_without_langfuse_the_local_zero_shot_prompt_is_served() -> None:
    prompt = load_served_prompt(Settings(app_env="ci"), registry=None)

    assert (prompt.name, prompt.version, prompt.source) == ("analyze_review", 2, "local")
    assert prompt.uses_examples is False


def test_the_prompt_under_the_configured_label_is_served() -> None:
    registry = FakeRegistry(version=2)

    prompt = load_served_prompt(Settings(app_env="ci", prompt_label="staging"), registry=registry)

    assert registry.labels == ["staging"]
    assert (prompt.version, prompt.source, prompt.langfuse_version) == (2, "langfuse", 42)


def test_a_few_shot_prompt_under_the_label_stops_the_app_at_startup() -> None:
    # Someone moved the label to v3 (few-shot) while FEWSHOT_STRATEGY=none: refusing to
    # start beats serving a prompt without its examples.
    with pytest.raises(ValueError, match=r"PROMPT_LABEL=production.*analyze_review@v3"):
        load_served_prompt(Settings(app_env="ci"), registry=FakeRegistry(version=3))


# --- Model call --------------------------------------------------------------------------


class FakeModelCall:
    def __init__(self, model: str) -> None:
        self.model = model
        self.calls = 0

    async def __call__(self, messages: Sequence[BaseMessage]) -> RawCall:
        self.calls += 1
        return RawCall(
            model=self.model,
            output=EMPTY,
            error=None,
            usage=TokenUsage(input_tokens=10, output_tokens=5),
            latency_ms=100.0,
        )


async def test_the_model_call_uses_the_configured_models_key_and_timeout() -> None:
    built: list[dict[str, object]] = []
    calls: dict[str, FakeModelCall] = {}

    def make_call(*, model: str, api_key: SecretStr, timeout_s: float) -> FakeModelCall:
        built.append({"model": model, "key": api_key.get_secret_value(), "timeout": timeout_s})
        calls[model] = FakeModelCall(model)
        return calls[model]

    settings = Settings(
        app_env="ci",
        google_api_key="g-key",
        primary_model="primary-m",
        fallback_model="fallback-m",
        llm_timeout_s=9,
    )
    call = build_model_call(settings, langfuse=None, make_call=make_call)
    raw = await call([HumanMessage(content="x")])

    assert built == [
        {"model": "primary-m", "key": "g-key", "timeout": 9},
        {"model": "fallback-m", "key": "g-key", "timeout": 9},
    ]
    assert raw.model == "primary-m"  # the primary answers; the fallback is not called
    assert (calls["primary-m"].calls, calls["fallback-m"].calls) == (1, 0)


# --- App startup -------------------------------------------------------------------------


def test_without_a_gemini_key_the_app_starts_and_analyze_is_503(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Local dev without a key: probes and docs still work; analysis says why it cannot.
    settings = Settings(app_env="ci", log_level="WARNING", api_keys=KEY)

    with TestClient(create_app(settings)) as client:
        response = client.post("/v1/analyze", json={"text": "pin trâu"}, headers={"X-API-Key": KEY})

    assert response.status_code == 503
    assert ErrorEnvelope.model_validate(response.json()).error.code == "llm_unavailable"
    # create_app installs its own stdout log handler (replacing pytest's), so read stdout.
    assert "GOOGLE_API_KEY is not set" in capsys.readouterr().out


def test_with_a_gemini_key_the_real_pipeline_is_built_at_startup() -> None:
    # Building clients makes no request, so a fake key is enough here.
    settings = Settings(app_env="ci", log_level="WARNING", google_api_key="fake", api_keys=KEY)

    with TestClient(create_app(settings)) as client:
        service = client.app.state.analysis_service  # type: ignore[attr-defined]

    assert service is not None


# --- Few-shot wiring (T13b) --------------------------------------------------------------

# One train review per aspect (indices 0..9), on 2-D unit vectors spread over a quarter turn.
POOL_REVIEWS = [
    GoldReview(
        split="train", index=i, text=f"ví dụ {aspect.value}", n_star=4, posted_at=None,
        labels=frozenset({AspectLabel(aspect, Sentiment.POSITIVE)}),
    )
    for i, aspect in enumerate(Aspect)
]  # fmt: skip
POOL = FewshotPool(
    reviews=POOL_REVIEWS,
    index=EmbeddingIndex(
        indices=np.arange(10, dtype=np.int64),
        vectors=np.array(
            [[math.cos(i * 0.15), math.sin(i * 0.15)] for i in range(10)], dtype=np.float32
        ),
        model="gemini-embedding-2",
    ),
)
STATIC = "9,0,1,2,3,4,5,6,7,8"  # covers every aspect, in this order


class FakeQueryEmbedder:
    def __init__(self, answer: list[float] | Exception | None = None, delay: float = 0) -> None:
        self.answer = answer if answer is not None else [1.0, 0.0]
        self.delay = delay

    async def aembed_query(self, text: str) -> list[float]:
        await asyncio.sleep(self.delay)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def _few_shot_settings(strategy: str) -> Settings:
    return Settings(
        app_env="ci", google_api_key="g-key", fewshot_strategy=strategy,
        fewshot_static_indices=STATIC, fewshot_k=3,
    )  # fmt: skip


def _analyze(strategy: str, embedder: FakeQueryEmbedder | None = None, **kwargs: float):  # type: ignore[no-untyped-def]
    return build_analyze(
        _few_shot_settings(strategy),
        langfuse=None,
        pool=POOL if strategy != "none" else None,
        embedder=embedder or FakeQueryEmbedder(),
        make_call=lambda **_: FakeModelCall("gemini-3.1-flash-lite"),
        **kwargs,
    )


def test_a_few_shot_strategy_needs_a_few_shot_prompt() -> None:
    # The label still serves v2 (zero-shot) while FEWSHOT_STRATEGY=static: refuse to start.
    with pytest.raises(ValueError, match=r"zero-shot.*FEWSHOT_STRATEGY=static"):
        load_served_prompt(_few_shot_settings("static"), registry=FakeRegistry(version=2))


@pytest.mark.parametrize(("strategy", "version"), [("none", 2), ("static", 3), ("dynamic", 3)])
def test_without_langfuse_the_local_prompt_matches_the_strategy(
    strategy: str, version: int
) -> None:
    prompt = load_served_prompt(_few_shot_settings(strategy), registry=None)

    assert prompt.version == version


async def test_zero_shot_shows_no_examples() -> None:
    analysis, trace_id = await _analyze("none")("pin trâu")

    assert (analysis.fewshot, analysis.examples, trace_id) == (None, (), None)


async def test_static_shows_the_configured_examples_in_order() -> None:
    analysis, _ = await _analyze("static")("pin trâu")

    assert analysis.fewshot == "static"
    assert analysis.examples == (9, 0, 1, 2, 3, 4, 5, 6, 7, 8)


async def test_dynamic_shows_the_k_nearest_examples() -> None:
    # Query [1, 0]: nearest are indices 0, 1, 2 (smallest angles), most similar last.
    analysis, _ = await _analyze("dynamic")("pin trâu")

    assert analysis.fewshot == "dynamic"
    assert analysis.examples == (2, 1, 0)


async def test_a_failed_query_embedding_degrades_to_static(
    caplog: pytest.LogCaptureFixture,
) -> None:
    analyze = _analyze("dynamic", FakeQueryEmbedder(TimeoutError("embedding timed out")))

    with caplog.at_level(logging.WARNING):
        analysis, _ = await analyze("pin trâu")

    assert analysis.result is not None  # the request is still answered
    assert analysis.fewshot == "static"  # and says how
    assert analysis.examples == (9, 0, 1, 2, 3, 4, 5, 6, 7, 8)
    assert "static" in caplog.text and "embedding timed out" in caplog.text


async def test_a_slow_query_embedding_degrades_to_static(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The selection is on every dynamic request's path: it gets a short time budget.
    analyze = _analyze("dynamic", FakeQueryEmbedder(delay=1.0), embed_timeout_s=0.05)

    with caplog.at_level(logging.WARNING):
        analysis, _ = await analyze("pin trâu")

    assert analysis.fewshot == "static"
    assert "TimeoutError" in caplog.text  # the log says why, even without a message


async def test_a_configuration_error_is_not_hidden_by_the_fallback() -> None:
    # A 3-D query against a 2-D pool means another embedding model: fail loudly.
    analyze = _analyze("dynamic", FakeQueryEmbedder([1.0, 0.0, 0.0]))

    with pytest.raises(ValueError, match="dimension"):
        await analyze("pin trâu")


@pytest.mark.parametrize("strategy", ["static", "dynamic"])
def test_a_few_shot_strategy_without_a_pool_stops_the_app(strategy: str) -> None:
    with pytest.raises(ValueError, match=r"upload_fewshot_pool\.py"):
        build_analyze(
            _few_shot_settings(strategy),
            langfuse=None,
            pool=None,
            embedder=FakeQueryEmbedder(),
            make_call=lambda **_: FakeModelCall("gemini-3.1-flash-lite"),
        )
