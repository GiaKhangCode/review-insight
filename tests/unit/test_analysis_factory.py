"""Building the real analysis pipeline from Settings (composition root). No network calls."""

from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import SecretStr

from review_insight.api.errors import ErrorEnvelope
from review_insight.config import Settings
from review_insight.domain.enums import Route, Urgency
from review_insight.domain.schemas import AnalysisResult
from review_insight.llm.analyzer import RawCall
from review_insight.llm.pricing import TokenUsage
from review_insight.llm.prompts import load_prompt_spec
from review_insight.main import create_app
from review_insight.services.factory import build_model_call, load_served_prompt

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
