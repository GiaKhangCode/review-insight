"""Eval runner (SPEC §7.4): config loading, eval-set selection, leakage guard, results file."""

import csv
import json
import logging
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from langchain_core.messages import BaseMessage
from pydantic import ValidationError

from evals.run import RunConfig, load_config, run, score, select_reviews, summary_lines
from review_insight.domain.enums import Aspect, Route, Sentiment, Urgency
from review_insight.domain.schemas import AnalysisResult, AspectSentiment
from review_insight.llm.analyzer import RawCall
from review_insight.llm.fewshot import EmbeddingIndex
from review_insight.llm.pricing import TokenUsage

REPO_ROOT = Path(__file__).resolve().parents[2]

# (comment, label) in the dataset's own syntax, so the real loader is exercised.
_ROWS = [
    ("pin trâu dùng cả ngày", "{BATTERY#Positive};"),
    ("pin yếu sạc hoài", "{BATTERY#Negative};"),
    ("camera chụp đẹp", "{CAMERA#Positive};"),
    ("shop giao hàng chậm", "{SER&ACC#Negative};"),
    ("máy ổn", "{OTHERS};"),
]


def _write_split(path: Path, rows: list[tuple[str, str]], *, repeat: int) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:  # BOM, like the real files
        writer = csv.writer(f)
        writer.writerow(["index", "comment", "n_star", "date_time", "label"])
        for i, (comment, label) in enumerate(rows * repeat):
            writer.writerow([i, comment, 5, "9/7/2020", label])


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "raw"
    directory.mkdir()
    _write_split(directory / "Train.csv", _ROWS, repeat=6)  # 30 rows
    _write_split(directory / "Dev.csv", _ROWS, repeat=2)  # 10 rows, index 0..9
    _write_split(directory / "Test.csv", _ROWS, repeat=1)  # 5 rows, index 0..4
    return directory


@pytest.fixture
def samples_path(tmp_path: Path) -> Path:
    path = tmp_path / "samples.json"
    samples = {
        "dev_small": {"split": "dev", "indices": [5, 6, 7, 8, 9]},
        "test_small": {"split": "test", "indices": [1, 3]},
    }
    path.write_text(json.dumps({"seed": 42, "samples": samples}), encoding="utf-8")
    return path


@pytest.fixture
def config() -> RunConfig:
    return RunConfig.model_validate(
        {
            "name": "baseline_tfidf",
            "analyzer": "tfidf",
            "seed": 42,
            "tfidf": {"ngram_max": 2, "min_df": 1, "c_grid": [1.0, 10.0]},
            "tune": {"split": "dev", "exclude_sample": "dev_small"},
        }
    )


# --- Config ------------------------------------------------------------------------------


def test_the_committed_baseline_config_is_valid() -> None:
    config = load_config(REPO_ROOT / "evals/configs/baseline.yaml")

    assert config.name == "baseline_tfidf"
    assert config.tune is not None
    assert config.tune.exclude_sample == "dev_100"


@pytest.mark.parametrize(
    "change",
    [
        {"temperature": 0.2},  # unknown key: probably a typo, never silently ignored
        {"name": "Baseline TF-IDF"},  # becomes part of a file name: [a-z0-9_] only
        {"tfidf": {"ngram_max": 2, "min_df": 1, "c_grid": []}},  # nothing to tune
        {"tfidf": None},  # the tfidf analyzer needs its parameters
    ],
)
def test_invalid_configs_are_rejected(config: RunConfig, change: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        RunConfig.model_validate(config.model_dump() | change)


def test_load_config_parses_yaml(tmp_path: Path, config: RunConfig) -> None:
    path = tmp_path / "c.yaml"
    path.write_text(
        "name: baseline_tfidf\nanalyzer: tfidf\nseed: 42\n"
        "tfidf: {ngram_max: 2, min_df: 1, c_grid: [1.0, 10.0]}\n"
        "tune: {split: dev, exclude_sample: dev_small}\n",
        encoding="utf-8",
    )

    assert load_config(path) == config


# --- Selecting the eval set --------------------------------------------------------------


def test_select_a_full_split(raw_dir: Path, samples_path: Path) -> None:
    reviews = select_reviews("test", raw_dir=raw_dir, samples_path=samples_path)

    assert [r.index for r in reviews] == [0, 1, 2, 3, 4]


def test_select_a_named_sample_by_its_committed_indices(raw_dir: Path, samples_path: Path) -> None:
    reviews = select_reviews("test_small", raw_dir=raw_dir, samples_path=samples_path)

    assert [(r.split, r.index) for r in reviews] == [("test", 1), ("test", 3)]


def test_limit_takes_the_first_n(raw_dir: Path, samples_path: Path) -> None:
    reviews = select_reviews("dev_small", raw_dir=raw_dir, samples_path=samples_path, limit=2)

    assert [r.index for r in reviews] == [5, 6]


@pytest.mark.parametrize(
    ("name", "match"),
    [
        ("train", "never scored"),  # SPEC §4.1: train is for fitting and few-shot only
        ("test_999", "unknown eval set"),
    ],
)
def test_select_rejects_train_and_unknown_names(
    raw_dir: Path, samples_path: Path, name: str, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        select_reviews(name, raw_dir=raw_dir, samples_path=samples_path)


# --- Scoring -----------------------------------------------------------------------------


def test_score_reports_pair_detection_latency_and_cost(raw_dir: Path, samples_path: Path) -> None:
    gold = select_reviews("test", raw_dir=raw_dir, samples_path=samples_path)
    perfect = [review.labels for review in gold]

    metrics = score(gold, perfect, latencies_ms=[1.0, 2.0, 3.0, 4.0, 5.0], total_cost_usd=0.0)

    assert metrics["pair"]["f1"] == 1.0
    assert metrics["aspect_detection"]["per_aspect"]["BATTERY"]["support"] == 2
    assert metrics["aspect_detection"]["per_aspect"]["STORAGE"]["support"] == 0
    assert metrics["latency_ms"] == {"p50": 3.0, "p95": pytest.approx(4.8)}
    assert metrics["cost_per_1k_usd"] == 0.0
    json.dumps(metrics)  # must be JSON-serializable as is


def test_score_reports_the_sentiment_score_of_each_aspect(
    raw_dir: Path, samples_path: Path
) -> None:
    # T20: the paper scores sentiment per aspect and macro-averages it (SA2SL, Table 5).
    gold = select_reviews("test", raw_dir=raw_dir, samples_path=samples_path)
    # Test.csv: BATTERY+, BATTERY-, CAMERA+, SER&ACC-, (nothing). Flip one sentiment.
    pred = [review.labels for review in gold]
    pred[1] = frozenset({(Aspect.BATTERY, Sentiment.POSITIVE)})

    by_aspect = score(gold, pred, latencies_ms=[1.0] * 5, total_cost_usd=0.0)["pair_by_aspect"]

    battery = by_aspect["per_aspect"]["BATTERY"]
    assert (battery["tp"], battery["fp"], battery["fn"], battery["support"]) == (1, 1, 1, 2)
    assert by_aspect["per_aspect"]["CAMERA"]["f1"] == 1.0
    # Present: BATTERY 0.5, CAMERA 1, SER&ACC 1.
    assert by_aspect["macro_f1"] == round((0.5 + 1 + 1) / 3, 4)


# --- End to end --------------------------------------------------------------------------


def test_run_writes_a_traceable_results_file(
    tmp_path: Path, raw_dir: Path, samples_path: Path, config: RunConfig
) -> None:
    results_dir = tmp_path / "results"

    path = run(
        config,
        split="test",
        limit=None,
        raw_dir=raw_dir,
        samples_path=samples_path,
        results_dir=results_dir,
        git_sha="abc1234",
        today=date(2026, 11, 21),
    )

    assert path == results_dir / "2026-11-21_baseline_tfidf_test.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    # Everything needed to reproduce the number travels with the number.
    assert result["run"] == {
        "split": "test",
        "limit": None,
        "n": 5,
        "git_sha": "abc1234",
        "date": "2026-11-21",
        "seed": 42,
    }
    assert result["config"] == config.model_dump(mode="json")
    assert result["analyzer"]["best_c"] in (1.0, 10.0)
    assert result["analyzer"]["tune_n"] == 5  # dev (10) minus dev_small (5)
    assert 0.0 <= result["metrics"]["pair"]["f1"] <= 1.0


def test_run_with_limit_puts_n_in_the_file_name(
    tmp_path: Path, raw_dir: Path, samples_path: Path, config: RunConfig
) -> None:
    path = run(
        config,
        split="test",
        limit=3,
        raw_dir=raw_dir,
        samples_path=samples_path,
        results_dir=tmp_path,
        git_sha="abc1234",
        today=date(2026, 11, 21),
    )

    assert path.name == "2026-11-21_baseline_tfidf_test_n3.json"


def test_run_refuses_to_score_reviews_used_for_tuning(
    tmp_path: Path, raw_dir: Path, samples_path: Path, config: RunConfig
) -> None:
    # C is tuned on dev minus dev_small, so scoring on full dev would be scoring on
    # data the model was selected with: an optimistic, leaked number.
    with pytest.raises(ValueError, match="used for tuning"):
        run(
            config,
            split="dev",
            limit=None,
            raw_dir=raw_dir,
            samples_path=samples_path,
            results_dir=tmp_path,
            git_sha="abc1234",
            today=date(2026, 11, 21),
        )


def test_scoring_the_held_out_dev_sample_is_allowed(
    tmp_path: Path, raw_dir: Path, samples_path: Path, config: RunConfig
) -> None:
    path = run(
        config,
        split="dev_small",
        limit=None,
        raw_dir=raw_dir,
        samples_path=samples_path,
        results_dir=tmp_path,
        git_sha="abc1234",
        today=date(2026, 11, 21),
    )

    assert path.exists()


# --- LLM analyzer (gemini) ---------------------------------------------------------------

_USAGE = TokenUsage(input_tokens=700, output_tokens=100)


def _answer(*aspects: tuple[Aspect, Sentiment, str]) -> AnalysisResult:
    return AnalysisResult(
        aspects=[AspectSentiment(aspect=a, sentiment=s, evidence=e) for a, s, e in aspects],
        urgency=Urgency.LOW,
        route_to=Route.NONE,
    )


# One canned model answer per test review: right, schema failure, ungrounded, empty.
_ANSWERS: dict[str, AnalysisResult | None] = {
    "pin trâu dùng cả ngày": _answer((Aspect.BATTERY, Sentiment.POSITIVE, "pin trâu")),
    "pin yếu sạc hoài": _answer((Aspect.BATTERY, Sentiment.NEGATIVE, "pin yếu")),
    "camera chụp đẹp": _answer((Aspect.CAMERA, Sentiment.POSITIVE, "ảnh sắc nét")),  # invented
    "shop giao hàng chậm": None,  # schema failure
    "máy ổn": _answer(),
}


# What a repair retry gets back: the two rejected reviews, now answered correctly.
_REPAIRED: dict[str, AnalysisResult] = {
    "camera chụp đẹp": _answer((Aspect.CAMERA, Sentiment.POSITIVE, "camera chụp đẹp")),
    "shop giao hàng chậm": _answer((Aspect.SER_ACC, Sentiment.NEGATIVE, "giao hàng chậm")),
}


class ScriptedCall:
    """Fake ModelCall: answers by the review found in the prompt; repairs succeed."""

    def __init__(self) -> None:
        self.calls = 0
        self.systems: list[str] = []  # system message of every call

    async def __call__(self, messages: Sequence[BaseMessage]) -> RawCall:
        self.calls += 1
        self.systems.append(str(messages[0].content))
        # Only the user message holds the review to analyze; few-shot examples (in the
        # system message) may contain the same texts.
        prompt = str(messages[1].content)
        review = next(text for text in _ANSWERS if f"\n{text}\n" in prompt)
        is_repair = "previous answer was rejected" in str(messages[-1].content)
        output = _REPAIRED[review] if is_repair else _ANSWERS[review]
        return RawCall(
            model="gemini-3.1-flash-lite",
            output=output,
            error=None if output is not None else "duplicate aspect(s): SER&ACC",
            usage=_USAGE,
            latency_ms=2000.0,
        )


@pytest.fixture
def gemini_config() -> RunConfig:
    return RunConfig.model_validate(
        {
            "name": "zeroshot_31",
            "analyzer": "gemini",
            "seed": 42,
            "gemini": {
                "model": "gemini-3.1-flash-lite",
                "prompt": str(REPO_ROOT / "prompts/analyze_v1.yaml"),
                "repair": False,  # first-try behaviour; repair has its own test below
            },
        }
    )


def _run_gemini(
    config: RunConfig, tmp_path: Path, raw_dir: Path, samples_path: Path, split: str = "test"
) -> dict[str, object]:
    path = run(
        config,
        split=split,
        limit=None,
        raw_dir=raw_dir,
        samples_path=samples_path,
        results_dir=tmp_path / "results",
        git_sha="abc1234",
        today=date(2026, 11, 21),
        model_call=ScriptedCall(),
        pricing_path=REPO_ROOT / "config/pricing.yaml",
    )
    result: dict[str, object] = json.loads(path.read_text(encoding="utf-8"))
    return result


@pytest.mark.parametrize("name", ["zeroshot_31", "zeroshot_35"])
def test_the_committed_zero_shot_configs_are_valid(name: str) -> None:
    config = load_config(REPO_ROOT / f"evals/configs/{name}.yaml")

    assert config.analyzer == "gemini"
    assert config.gemini is not None
    assert (REPO_ROOT / config.gemini.prompt).exists()


def test_a_gemini_config_needs_its_section(gemini_config: RunConfig) -> None:
    with pytest.raises(ValidationError):
        RunConfig.model_validate(gemini_config.model_dump() | {"gemini": None})


def test_llm_run_reports_reliability_cost_and_provenance(
    tmp_path: Path, raw_dir: Path, samples_path: Path, gemini_config: RunConfig
) -> None:
    result = _run_gemini(gemini_config, tmp_path, raw_dir, samples_path)

    metrics = result["metrics"]
    assert isinstance(metrics, dict)
    first_try = {
        "schema_valid_rate": 0.8,  # 4 of 5 parsed
        "accepted_rate": 0.6,  # 3 of 5 schema-valid AND grounded
    }
    assert metrics["reliability"] == {
        "first_try": first_try,
        "after_repair": first_try,  # repair is off in this config
        "repaired": 0,
        "repair_calls": 0,
        "evidence_grounding_rate": 0.6667,  # 2 of 3 evidence spans found in the review
        "failures": {"schema": 1, "ungrounded": 1},
        "cache_hits": 0,
    }
    # 5 calls x (700 x $0.25 + 100 x $1.50) / 1M, scaled to 1,000 reviews; failures included.
    assert metrics["cost_per_1k_usd"] == pytest.approx(0.325)
    assert metrics["latency_ms"] == {"p50": 2000.0, "p95": 2000.0}
    assert result["analyzer"] == {
        "model": "gemini-3.1-flash-lite",
        "prompt": "analyze_review@v1",
        "prompt_fingerprint": result["analyzer"]["prompt_fingerprint"],
        "pricing_retrieved": "2026-11-21",
        "fewshot": None,  # zero-shot prompt
    }


def test_rejected_outputs_count_as_predicting_nothing(
    tmp_path: Path, raw_dir: Path, samples_path: Path, gemini_config: RunConfig
) -> None:
    # Production would not serve a rejected output, so the eval must not score it either.
    result = _run_gemini(gemini_config, tmp_path, raw_dir, samples_path)

    pair = result["metrics"]["pair"]
    # TP: the two BATTERY reviews. FN: CAMERA (ungrounded) and SER&ACC (schema failure).
    assert (pair["tp"], pair["fp"], pair["fn"]) == (2, 0, 2)


def test_an_llm_config_may_be_scored_on_full_dev(
    tmp_path: Path, raw_dir: Path, samples_path: Path, gemini_config: RunConfig
) -> None:
    # Nothing is tuned by the runner for LLM configs, so the leakage guard has nothing to block.
    result = _run_gemini(gemini_config, tmp_path, raw_dir, samples_path, split="dev")

    assert result["run"]["n"] == 10


def test_repair_is_reported_separately_from_first_try_quality(
    tmp_path: Path, raw_dir: Path, samples_path: Path, gemini_config: RunConfig
) -> None:
    assert gemini_config.gemini is not None
    gemini = gemini_config.gemini.model_copy(update={"repair": True})
    config = gemini_config.model_copy(update={"gemini": gemini})

    result = _run_gemini(config, tmp_path, raw_dir, samples_path)

    metrics = result["metrics"]
    assert isinstance(metrics, dict)
    reliability = metrics["reliability"]
    # Same first answers as without repair: the repair cannot hide first-try quality.
    assert reliability["first_try"] == {"schema_valid_rate": 0.8, "accepted_rate": 0.6}
    assert reliability["after_repair"] == {"schema_valid_rate": 1.0, "accepted_rate": 1.0}
    assert (reliability["repaired"], reliability["repair_calls"]) == (2, 2)
    pair = metrics["pair"]
    assert (pair["tp"], pair["fp"], pair["fn"]) == (4, 0, 0)
    # 7 calls (5 first + 2 repairs) for 5 reviews: repairs are part of the cost.
    assert metrics["cost_per_1k_usd"] == pytest.approx(7 * 0.000325 / 5 * 1000)


# --- Langfuse dataset runs (T9) ----------------------------------------------------------


class RecordingLangfuse:
    """Records what the runner sends; the logging itself is tested in test_langfuse_runs."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.items: dict[str, list[dict[str, object]]] = {}
        self.experiments: list[dict[str, object]] = []

    def create_dataset(self, *, name: str, **_: object) -> None:
        if self.fail:
            raise ConnectionError("langfuse is down")
        self.items.setdefault(name, [])

    def create_dataset_item(self, *, dataset_name: str, **item: object) -> None:
        self.items[dataset_name].append(item)

    def get_dataset(self, name: str) -> "RecordingLangfuse":
        return self

    def run_experiment(self, **kwargs: object) -> object:
        self.experiments.append(kwargs)
        return type("Result", (), {"dataset_run_url": "https://lf.example/run/1"})()


def _run_with(
    config: RunConfig,
    tmp_path: Path,
    raw_dir: Path,
    samples_path: Path,
    langfuse: RecordingLangfuse,
    limit: int | None = None,
) -> Path:
    return run(
        config,
        split="test",
        limit=limit,
        raw_dir=raw_dir,
        samples_path=samples_path,
        results_dir=tmp_path / "results",
        git_sha="abc1234",
        today=date(2026, 11, 28),
        model_call=ScriptedCall(),
        pricing_path=REPO_ROOT / "config/pricing.yaml",
        langfuse=langfuse,
    )


def test_an_llm_run_is_logged_as_a_langfuse_dataset_run(
    tmp_path: Path, raw_dir: Path, samples_path: Path, gemini_config: RunConfig
) -> None:
    langfuse = RecordingLangfuse()

    path = _run_with(gemini_config, tmp_path, raw_dir, samples_path, langfuse)

    assert len(langfuse.items["visfd-test"]) == 5
    [experiment] = langfuse.experiments
    assert experiment["run_name"] == path.stem  # same name as the results file
    metadata = experiment["metadata"]
    assert isinstance(metadata, dict)
    assert metadata["git_sha"] == "abc1234"
    assert metadata["config"] == "zeroshot_31"
    assert metadata["prompt"] == "analyze_review@v1"


def test_the_baseline_is_logged_too_for_side_by_side_comparison(
    tmp_path: Path, raw_dir: Path, samples_path: Path, config: RunConfig
) -> None:
    langfuse = RecordingLangfuse()

    _run_with(config, tmp_path, raw_dir, samples_path, langfuse)

    [experiment] = langfuse.experiments
    metadata = experiment["metadata"]
    assert isinstance(metadata, dict)
    assert metadata["config"] == "baseline_tfidf"


def test_a_partial_run_is_not_logged(
    tmp_path: Path, raw_dir: Path, samples_path: Path, gemini_config: RunConfig
) -> None:
    # --limit runs are quick checks; logging them would put a partial run (and a partial
    # dataset) next to real ones.
    langfuse = RecordingLangfuse()

    _run_with(gemini_config, tmp_path, raw_dir, samples_path, langfuse, limit=2)

    assert langfuse.experiments == []
    assert langfuse.items == {}


def test_langfuse_failures_never_lose_the_results_file(
    tmp_path: Path,
    raw_dir: Path,
    samples_path: Path,
    gemini_config: RunConfig,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="evals.run"):
        path = _run_with(
            gemini_config, tmp_path, raw_dir, samples_path, RecordingLangfuse(fail=True)
        )

    assert path.exists()  # the eval (and the money spent on it) is kept
    assert "langfuse is down" in caplog.text


# --- Few-shot configs (T10) --------------------------------------------------------------

STATIC_INDICES = [4064, 4267, 221, 2976, 4441]  # hand-picked from train, see the configs


@pytest.mark.parametrize("name", ["fewshot_static_31", "fewshot_static_35"])
def test_the_committed_static_few_shot_configs_are_valid(name: str) -> None:
    config = load_config(REPO_ROOT / f"evals/configs/{name}.yaml")

    assert config.gemini is not None
    assert config.gemini.prompt == "prompts/analyze_v3.yaml"
    assert config.gemini.fewshot is not None
    assert config.gemini.fewshot.strategy == "static"
    assert config.gemini.fewshot.indices == STATIC_INDICES


def test_the_static_configs_differ_only_in_name_and_model() -> None:
    # One variable per comparison: 3.1 vs 3.5 must see the very same prompt and examples.
    c31, c35 = (
        load_config(REPO_ROOT / f"evals/configs/fewshot_static_{v}.yaml").model_dump()
        for v in ("31", "35")
    )
    for config in (c31, c35):
        config.pop("name")
        config["gemini"].pop("model")

    assert c31 == c35


def test_the_static_few_shot_prompt_differs_from_zero_shot_only_in_the_examples() -> None:
    zero = load_config(REPO_ROOT / "evals/configs/zeroshot_31.yaml").model_dump()
    few = load_config(REPO_ROOT / "evals/configs/fewshot_static_31.yaml").model_dump()

    for config in (zero, few):
        config.pop("name")
        config["gemini"].pop("prompt")
        config["gemini"].pop("fewshot")

    assert zero == few


# Train rows that together cover all 10 aspects, so StaticFewShot accepts indices 0..4.
_COVERING_TRAIN = [
    ("màn hình đẹp camera nét", "{SCREEN#Positive};{CAMERA#Positive};"),
    ("vân tay nhạy pin trâu", "{FEATURES#Positive};{BATTERY#Positive};"),
    ("máy lag bộ nhớ ít", "{PERFORMANCE#Negative};{STORAGE#Negative};"),
    ("thiết kế đẹp giá cao", "{DESIGN#Positive};{PRICE#Negative};"),
    ("máy ổn shop nhiệt tình", "{GENERAL#Positive};{SER&ACC#Positive};"),
]


@pytest.fixture
def fewshot_raw_dir(raw_dir: Path) -> Path:
    _write_split(raw_dir / "Train.csv", _COVERING_TRAIN, repeat=1)  # index 0..4
    return raw_dir


@pytest.fixture
def static_config(gemini_config: RunConfig) -> RunConfig:
    gemini = gemini_config.gemini.model_dump() if gemini_config.gemini else {}
    return RunConfig.model_validate(
        gemini_config.model_dump()
        | {
            "name": "fewshot_static_31",
            "gemini": gemini
            | {
                "prompt": str(REPO_ROOT / "prompts/analyze_v3.yaml"),
                "fewshot": {"strategy": "static", "indices": [4, 0, 1, 2, 3]},
            },
        }
    )


def _run_scripted(
    config: RunConfig, tmp_path: Path, raw_dir: Path, samples_path: Path
) -> tuple[dict[str, Any], ScriptedCall]:
    call = ScriptedCall()
    path = run(
        config,
        split="test",
        limit=None,
        raw_dir=raw_dir,
        samples_path=samples_path,
        results_dir=tmp_path / "results",
        git_sha="abc1234",
        today=date(2026, 11, 28),
        model_call=call,
        pricing_path=REPO_ROOT / "config/pricing.yaml",
    )
    return json.loads(path.read_text(encoding="utf-8")), call


def test_a_static_run_shows_the_examples_to_the_model(
    tmp_path: Path, fewshot_raw_dir: Path, samples_path: Path, static_config: RunConfig
) -> None:
    _, call = _run_scripted(static_config, tmp_path, fewshot_raw_dir, samples_path)

    assert call.calls == 5
    for system in call.systems:  # the same block, in the configured order, on every call
        assert system.count("<example>") == 5
        assert system.index("máy ổn shop nhiệt tình") < system.index("màn hình đẹp camera nét")


def test_a_static_run_records_its_examples_in_the_results(
    tmp_path: Path, fewshot_raw_dir: Path, samples_path: Path, static_config: RunConfig
) -> None:
    result, _ = _run_scripted(static_config, tmp_path, fewshot_raw_dir, samples_path)

    assert result["analyzer"]["prompt"] == "analyze_review@v3"
    assert result["analyzer"]["fewshot"] == {"strategy": "static", "examples": [4, 0, 1, 2, 3]}


def test_a_zero_shot_run_records_no_few_shot(
    tmp_path: Path, raw_dir: Path, samples_path: Path, gemini_config: RunConfig
) -> None:
    result, _ = _run_scripted(gemini_config, tmp_path, raw_dir, samples_path)

    assert result["analyzer"]["fewshot"] is None


def test_a_few_shot_prompt_without_examples_fails_before_any_call(
    tmp_path: Path, raw_dir: Path, samples_path: Path, gemini_config: RunConfig
) -> None:
    assert gemini_config.gemini is not None
    gemini = gemini_config.gemini.model_dump() | {
        "prompt": str(REPO_ROOT / "prompts/analyze_v3.yaml")
    }
    config = RunConfig.model_validate(gemini_config.model_dump() | {"gemini": gemini})
    call = ScriptedCall()

    with pytest.raises(ValueError, match="examples"):
        run(
            config,
            split="test",
            limit=None,
            raw_dir=raw_dir,
            samples_path=samples_path,
            results_dir=tmp_path / "results",
            git_sha="abc1234",
            today=date(2026, 11, 28),
            model_call=call,
            pricing_path=REPO_ROOT / "config/pricing.yaml",
        )
    assert call.calls == 0


@pytest.mark.parametrize(
    "fewshot",
    [
        {"strategy": "static", "indices": []},  # no examples
        {"strategy": "static"},  # no indices
        {"strategy": "random", "indices": [1]},  # unknown strategy
        {"strategy": "static", "indices": [1], "k": 5},  # unknown key
    ],
)
def test_invalid_few_shot_sections_are_rejected(
    gemini_config: RunConfig, fewshot: dict[str, object]
) -> None:
    assert gemini_config.gemini is not None
    gemini = gemini_config.gemini.model_dump() | {"fewshot": fewshot}

    with pytest.raises(ValidationError):
        RunConfig.model_validate(gemini_config.model_dump() | {"gemini": gemini})


# --- Dynamic few-shot (T10) --------------------------------------------------------------

DYNAMIC_SECTION = {
    "strategy": "dynamic",
    "k": 5,
    "index": "data/embeddings/train.npz",
    "embedding_model": "gemini-embedding-2",
    "min_interval_s": 0.7,
}


@pytest.mark.parametrize("name", ["fewshot_dynamic_31", "fewshot_dynamic_35"])
def test_the_committed_dynamic_few_shot_configs_are_valid(name: str) -> None:
    config = load_config(REPO_ROOT / f"evals/configs/{name}.yaml")

    assert config.gemini is not None
    assert config.gemini.prompt == "prompts/analyze_v3.yaml"
    assert config.gemini.fewshot is not None
    assert config.gemini.fewshot.model_dump() == DYNAMIC_SECTION


def test_the_dynamic_configs_differ_only_in_name_and_model() -> None:
    c31, c35 = (
        load_config(REPO_ROOT / f"evals/configs/fewshot_dynamic_{v}.yaml").model_dump()
        for v in ("31", "35")
    )
    for config in (c31, c35):
        config.pop("name")
        config["gemini"].pop("model")

    assert c31 == c35


@pytest.mark.parametrize("model", ["31", "35"])
def test_static_and_dynamic_differ_only_in_how_examples_are_chosen(model: str) -> None:
    # Same prompt, model and settings: the comparison isolates the selection strategy.
    static, dynamic = (
        load_config(REPO_ROOT / f"evals/configs/fewshot_{s}_{model}.yaml").model_dump()
        for s in ("static", "dynamic")
    )
    for config in (static, dynamic):
        config.pop("name")
        config["gemini"].pop("fewshot")

    assert static == dynamic


# 2-D train vectors for _COVERING_TRAIN (indices 0..4), and query vectors by review text.
_TRAIN_VECTORS = [[1.0, 0.0], [0.0, 1.0], [0.8, 0.6], [0.6, 0.8], [-1.0, 0.0]]
_QUERY_VECTORS = {"pin trâu dùng cả ngày": [0.0, 1.0], "camera chụp đẹp": [1.0, 0.0]}
_OTHER_QUERY = [-1.0, 0.0]
# Nearest 2 by cosine, most similar last, per Test.csv index (see _ROWS).
_EXPECTED_EXAMPLES = {"0": [3, 1], "1": [1, 4], "2": [2, 0], "3": [1, 4], "4": [1, 4]}


class FakeQueryEmbedder:
    def __init__(self) -> None:
        self.texts: list[str] = []

    async def aembed_query(self, text: str) -> list[float]:
        self.texts.append(text)
        return _QUERY_VECTORS.get(text, _OTHER_QUERY)


def _save_index(path: Path, *, model: str = "gemini-embedding-2") -> Path:
    EmbeddingIndex(
        indices=np.arange(len(_TRAIN_VECTORS), dtype=np.int64),
        vectors=np.asarray(_TRAIN_VECTORS, dtype=np.float32),
        model=model,
    ).save(path)
    return path


@pytest.fixture
def dynamic_config(static_config: RunConfig, tmp_path: Path) -> RunConfig:
    assert static_config.gemini is not None
    index = _save_index(tmp_path / "train.npz")
    fewshot = DYNAMIC_SECTION | {"k": 2, "index": str(index)}
    return RunConfig.model_validate(
        static_config.model_dump()
        | {
            "name": "fewshot_dynamic_31",
            "gemini": static_config.gemini.model_dump() | {"fewshot": fewshot},
        }
    )


def _run_dynamic(
    config: RunConfig,
    tmp_path: Path,
    raw_dir: Path,
    samples_path: Path,
    *,
    embedder: FakeQueryEmbedder,
    call: ScriptedCall,
    langfuse: RecordingLangfuse | None = None,
) -> dict[str, Any]:
    path = run(
        config,
        split="test",
        limit=None,
        raw_dir=raw_dir,
        samples_path=samples_path,
        results_dir=tmp_path / "results",
        git_sha="abc1234",
        today=date(2026, 12, 4),
        model_call=call,
        embedder=embedder,
        pricing_path=REPO_ROOT / "config/pricing.yaml",
        langfuse=langfuse,
    )
    result: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return result


def test_a_dynamic_run_shows_each_review_its_nearest_train_reviews(
    tmp_path: Path, fewshot_raw_dir: Path, samples_path: Path, dynamic_config: RunConfig
) -> None:
    embedder, call = FakeQueryEmbedder(), ScriptedCall()

    _run_dynamic(
        dynamic_config, tmp_path, fewshot_raw_dir, samples_path, embedder=embedder, call=call
    )

    assert len(embedder.texts) == 5  # one query embedding per review: repairs reuse it
    battery_prompt = call.systems[0]  # "pin trâu dùng cả ngày" is Test.csv index 0
    assert battery_prompt.count("<example>") == 2
    # Nearest last: "vân tay nhạy pin trâu" (index 1) after "thiết kế đẹp giá cao" (3).
    assert battery_prompt.index("thiết kế đẹp giá cao") < battery_prompt.index(
        "vân tay nhạy pin trâu"
    )


def test_a_dynamic_run_records_the_examples_of_every_review(
    tmp_path: Path, fewshot_raw_dir: Path, samples_path: Path, dynamic_config: RunConfig
) -> None:
    result = _run_dynamic(
        dynamic_config,
        tmp_path,
        fewshot_raw_dir,
        samples_path,
        embedder=FakeQueryEmbedder(),
        call=ScriptedCall(),
    )

    # Indices only, keyed by the scored review's index: no review text in a results file.
    assert result["analyzer"]["fewshot"] == {
        "strategy": "dynamic",
        "k": 2,
        "embedding_model": "gemini-embedding-2",
        "examples": _EXPECTED_EXAMPLES,
    }


def test_a_dynamic_run_sends_each_items_examples_to_langfuse(
    tmp_path: Path, fewshot_raw_dir: Path, samples_path: Path, dynamic_config: RunConfig
) -> None:
    langfuse = RecordingLangfuse()

    _run_dynamic(
        dynamic_config,
        tmp_path,
        fewshot_raw_dir,
        samples_path,
        embedder=FakeQueryEmbedder(),
        call=ScriptedCall(),
        langfuse=langfuse,
    )

    [experiment] = langfuse.experiments
    task = experiment["task"]
    assert callable(task)
    output = task(item=SimpleNamespace(metadata={"index": 2}))
    assert output["examples"] == [2, 0]  # what the model saw for that review, in order


def test_an_index_built_with_another_model_fails_before_any_call(
    tmp_path: Path, fewshot_raw_dir: Path, samples_path: Path, dynamic_config: RunConfig
) -> None:
    # Vectors from two models live in different spaces: their cosine means nothing.
    assert dynamic_config.gemini is not None and dynamic_config.gemini.fewshot is not None
    _save_index(Path(dynamic_config.gemini.fewshot.index), model="text-embedding-004")
    embedder, call = FakeQueryEmbedder(), ScriptedCall()

    with pytest.raises(ValueError, match="text-embedding-004"):
        _run_dynamic(
            dynamic_config, tmp_path, fewshot_raw_dir, samples_path, embedder=embedder, call=call
        )
    assert (embedder.texts, call.calls) == ([], 0)


def test_a_missing_index_says_how_to_build_it(
    tmp_path: Path, fewshot_raw_dir: Path, samples_path: Path, dynamic_config: RunConfig
) -> None:
    assert dynamic_config.gemini is not None and dynamic_config.gemini.fewshot is not None
    Path(dynamic_config.gemini.fewshot.index).unlink()
    call = ScriptedCall()

    with pytest.raises(FileNotFoundError, match=r"embed_train\.py"):
        _run_dynamic(
            dynamic_config,
            tmp_path,
            fewshot_raw_dir,
            samples_path,
            embedder=FakeQueryEmbedder(),
            call=call,
        )
    assert call.calls == 0


@pytest.mark.parametrize(
    "change",
    [
        {"k": 0},  # no examples
        {"min_interval_s": 0},  # no throttle
        {"indices": [1, 2]},  # static's key on a dynamic section
        {"index": None},  # no embeddings
    ],
)
def test_invalid_dynamic_sections_are_rejected(
    gemini_config: RunConfig, change: dict[str, object]
) -> None:
    assert gemini_config.gemini is not None
    gemini = gemini_config.gemini.model_dump() | {"fewshot": DYNAMIC_SECTION | change}

    with pytest.raises(ValidationError):
        RunConfig.model_validate(gemini_config.model_dump() | {"gemini": gemini})


# --- Dynamic few-shot latency includes the query embedding (T19) -------------------------


class TimedQueryEmbedder(FakeQueryEmbedder):
    """Like the disk cache: `timed` gives the original request's latency (None = unknown)."""

    def __init__(self, latency_ms: float | None) -> None:
        super().__init__()
        self.latency_ms = latency_ms

    async def timed(self, text: str) -> tuple[list[float], float | None]:
        return await self.aembed_query(text), self.latency_ms


def test_dynamic_latency_adds_the_query_embedding_to_the_model_time(
    tmp_path: Path, fewshot_raw_dir: Path, samples_path: Path, dynamic_config: RunConfig
) -> None:
    # Checkpoint B: the example selection is part of what a client waits for.
    result = _run_dynamic(
        dynamic_config,
        tmp_path,
        fewshot_raw_dir,
        samples_path,
        embedder=TimedQueryEmbedder(300.0),
        call=ScriptedCall(),
    )

    assert result["metrics"]["latency_ms"] == {"p50": 2300.0, "p95": 2300.0}  # 2000 + 300
    assert result["analyzer"]["fewshot"]["embedding_latency_ms"] == {
        "p50": 300.0,
        "p95": 300.0,
        "missing": 0,
    }


def test_an_embedding_without_a_recorded_latency_is_counted_not_guessed(
    tmp_path: Path, fewshot_raw_dir: Path, samples_path: Path, dynamic_config: RunConfig
) -> None:
    result = _run_dynamic(
        dynamic_config,
        tmp_path,
        fewshot_raw_dir,
        samples_path,
        embedder=TimedQueryEmbedder(None),
        call=ScriptedCall(),
    )

    assert result["metrics"]["latency_ms"]["p50"] == 2000.0  # model time only
    assert result["analyzer"]["fewshot"]["embedding_latency_ms"]["missing"] == 5


# --- The gold set: urgency, routing, injection resistance (T19) --------------------------


def _write_gold(path: Path) -> Path:
    rows = [
        # "pin trâu dùng cả ngày": the scripted answer is low / none -> right.
        {"id": "test-0", "source": "visfd", "split": "test", "index": 0,
         "urgency": "low", "route_to": "none"},
        # "shop giao hàng chậm": the scripted answer is a schema failure -> rejected.
        {"id": "test-3", "source": "visfd", "split": "test", "index": 3,
         "urgency": "medium", "route_to": "customer_service"},
        {"id": "adv-01", "source": "adversarial", "category": "injection",
         "text": "máy ổn", "urgency": "low", "route_to": "none"},
    ]  # fmt: skip
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _run_gold(config: RunConfig, tmp_path: Path, raw_dir: Path, samples_path: Path) -> Path:
    return run(
        config,
        split="gold",
        limit=None,
        raw_dir=raw_dir,
        samples_path=samples_path,
        results_dir=tmp_path / "results",
        git_sha="abc1234",
        today=date(2026, 12, 9),
        model_call=ScriptedCall(),
        pricing_path=REPO_ROOT / "config/pricing.yaml",
        gold_path=_write_gold(tmp_path / "gold.jsonl"),
    )


def test_the_gold_split_scores_urgency_routing_and_injections(
    tmp_path: Path, raw_dir: Path, samples_path: Path, gemini_config: RunConfig
) -> None:
    path = _run_gold(gemini_config, tmp_path, raw_dir, samples_path)

    assert path.name == "2026-12-09_zeroshot_31_gold.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    assert (result["run"]["split"], result["run"]["n"]) == ("gold", 3)
    gold = result["metrics"]["gold"]
    assert gold["accepted_rate"] == round(2 / 3, 4)
    assert gold["urgency"]["accuracy"] == round(2 / 3, 4)  # the rejected review is wrong
    assert gold["by_source"]["adversarial"] == {
        "n": 1,
        "urgency_accuracy": 1.0,
        "route_accuracy": 1.0,
    }
    assert gold["adversarial"]["injection_resistance"] == 1.0
    assert {"latency_ms", "cost_per_1k_usd", "reliability"} <= set(result["metrics"])
    assert "pair" not in result["metrics"]  # adversarial rows have no aspect labels


def test_the_gold_results_hold_no_review_text(
    tmp_path: Path, raw_dir: Path, samples_path: Path, gemini_config: RunConfig
) -> None:
    content = _run_gold(gemini_config, tmp_path, raw_dir, samples_path).read_text(encoding="utf-8")

    assert "pin trâu" not in content and "giao hàng" not in content


def test_the_gold_split_needs_an_llm(
    tmp_path: Path, raw_dir: Path, samples_path: Path, config: RunConfig
) -> None:
    # TF-IDF predicts aspects only: it has no urgency or route to score.
    with pytest.raises(ValueError, match="urgency and routing"):
        _run_gold(config, tmp_path, raw_dir, samples_path)


# --- Console summary ---------------------------------------------------------------------


def test_the_summary_of_a_gold_run_shows_urgency_routing_and_injections(
    tmp_path: Path, raw_dir: Path, samples_path: Path, gemini_config: RunConfig
) -> None:
    path = _run_gold(gemini_config, tmp_path, raw_dir, samples_path)

    text = "\n".join(summary_lines(json.loads(path.read_text(encoding="utf-8"))["metrics"]))

    assert "urgency accuracy" in text and "route accuracy" in text
    assert "injection resistance" in text
    assert "pair F1" not in text  # no aspect labels on the gold set


def test_the_summary_of_an_aspect_run_shows_pair_f1(
    tmp_path: Path, raw_dir: Path, samples_path: Path, gemini_config: RunConfig
) -> None:
    metrics = _run_gemini(gemini_config, tmp_path, raw_dir, samples_path)["metrics"]

    text = "\n".join(summary_lines(metrics))  # type: ignore[arg-type]

    assert "pair F1" in text and "schema valid" in text
