"""Eval runner (SPEC §7.4): fit/tune an analyzer, score it on an eval set, write a results file.

Usage:
    uv run python -m evals.run --config evals/configs/baseline.yaml --split test_500
    uv run python -m evals.run --config evals/configs/zeroshot_31.yaml --split dev_100

`--split` is a full split (dev, test), a committed sample (dev_100, test_500, smoke_50), or
`gold`: the hand-labelled urgency/routing set (evals/data/urgency_routing_gold.jsonl).
Results go to evals/results/<date>_<config>_<split>[_n<limit>].json, with the config,
git sha and seed, so every number can be traced back to what produced it.

LLM runs replay paid responses from evals/.cache/, so an interrupted run (timeout, quota)
resumes for free: run the same command again.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol, Self, runtime_checkable

import yaml
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langfuse import Langfuse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from evals.baseline_tfidf import TfidfBaseline, tune_c
from evals.gold import GOLD_PATH, load_gold
from evals.gold_eval import GoldItem, GoldPrediction, gold_items, score_gold
from evals.langfuse_runs import DatasetsClient, log_dataset_run, pairs_json
from evals.metrics import (
    PRF,
    Pair,
    aspect_detection_scores,
    cost_per_1k,
    latency_percentiles,
    pair_scores,
    pair_scores_by_aspect,
)
from evals.model_cache import (
    DEFAULT_CACHE_DIR,
    DEFAULT_EMBEDDING_CACHE_DIR,
    DiskCachedCall,
    DiskCachedEmbedder,
    RetryingEmbedder,
    ThrottledCall,
    ThrottledEmbedder,
)
from review_insight.config import Settings
from review_insight.data.visfd import GoldReview, Split, load_split
from review_insight.domain.enums import Route, Urgency
from review_insight.llm.analyzer import ModelCall, ReviewAnalyzer, build_gemini_call
from review_insight.llm.fewshot import (
    EMBEDDING_TASK_TYPE,
    DynamicFewShot,
    EmbeddingIndex,
    FewShotStrategy,
    QueryEmbedder,
    StaticFewShot,
)
from review_insight.llm.pricing import DEFAULT_PRICING_PATH, PriceTable, load_price_table
from review_insight.llm.prompts import load_prompt
from review_insight.llm.resilience import RetryingCall
from review_insight.observability.langfuse import TracedCall, build_langfuse

logger = logging.getLogger(__name__)

RAW_DIR = Path("data/raw/UIT-ViSFD")
SAMPLES_PATH = Path("evals/data/samples.json")
RESULTS_DIR = Path("evals/results")

# `--split gold`: the hand-labelled urgency/routing set (T18), scored with evals/gold_eval.py.
GOLD_SPLIT = "gold"

# Splits that may be scored. `train` is deliberately absent (SPEC §4.1).
_SCORABLE: dict[str, Split] = {"dev": "dev", "test": "test"}


# --- Config ------------------------------------------------------------------------------


class _Strict(BaseModel):
    # A typo in a config key must fail loudly, not silently fall back to a default.
    model_config = ConfigDict(extra="forbid", frozen=True)


class TfidfParams(_Strict):
    ngram_max: int = Field(ge=1, le=3)
    min_df: int = Field(ge=1)
    c_grid: list[Annotated[float, Field(gt=0)]] = Field(min_length=1)


class TuneParams(_Strict):
    split: Literal["dev"]  # hyperparameters are never chosen on test
    exclude_sample: str | None = None


class StaticFewShotParams(_Strict):
    strategy: Literal["static"]
    # Train review indices, shown in this order. Indices only: review text is never committed.
    indices: list[int] = Field(min_length=1)


class DynamicFewShotParams(_Strict):
    strategy: Literal["dynamic"]
    k: int = Field(ge=1)
    # Precomputed train vectors (scripts/embed_train.py), relative to the repo root.
    index: str
    # Must be the model that built the index: vectors of two models are not comparable.
    embedding_model: str
    # Between query-embedding request starts. 0.7 s = ~86 RPM, under the 100 RPM limit.
    min_interval_s: float = Field(gt=0)


# `strategy` picks the class, so a key of the other strategy is an error, not ignored.
FewShotParams = Annotated[
    StaticFewShotParams | DynamicFewShotParams, Field(discriminator="strategy")
]


class GeminiParams(_Strict):
    model: str
    prompt: str  # path to a prompts/*.yaml file, relative to the repo root
    # 5 s between request starts = 12 RPM, under the free tier's 15 RPM (docs/GEMINI.md).
    min_interval_s: float = Field(default=5.0, gt=0)
    # One repair retry for rejected answers. First-try quality is reported either way.
    repair: bool = True
    # None for a zero-shot prompt. The prompt and this section must agree (checked when
    # the analyzer is built, before any call).
    fewshot: FewShotParams | None = None


class RunConfig(_Strict):
    name: str = Field(pattern=r"^[a-z0-9_]+$")  # used in the results file name
    analyzer: Literal["tfidf", "gemini"]
    seed: int
    tfidf: TfidfParams | None = None
    tune: TuneParams | None = None
    gemini: GeminiParams | None = None

    @model_validator(mode="after")
    def _analyzer_has_its_sections(self) -> Self:
        if self.analyzer == "tfidf" and (self.tfidf is None or self.tune is None):
            raise ValueError("analyzer 'tfidf' needs both a 'tfidf' and a 'tune' section")
        if self.analyzer == "gemini" and self.gemini is None:
            raise ValueError("analyzer 'gemini' needs a 'gemini' section")
        return self


def load_config(path: Path) -> RunConfig:
    # safe_load builds only plain types (dict, list, str, ...), never arbitrary objects.
    return RunConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


# --- Eval sets ---------------------------------------------------------------------------


class _Sample(BaseModel):
    split: Split
    indices: list[int]


class _SamplesFile(BaseModel):
    samples: dict[str, _Sample]  # other top-level keys (dataset, seed, ...) are metadata


def _load_samples(path: Path) -> dict[str, _Sample]:
    return _SamplesFile.model_validate_json(path.read_text(encoding="utf-8")).samples


def _pick(reviews: Sequence[GoldReview], indices: Sequence[int]) -> list[GoldReview]:
    by_index = {review.index: review for review in reviews}
    missing = [i for i in indices if i not in by_index]
    if missing:
        raise ValueError(f"sample indices not found in the split: {missing[:5]}")
    return [by_index[i] for i in indices]


def select_reviews(
    name: str, *, raw_dir: Path, samples_path: Path, limit: int | None = None
) -> list[GoldReview]:
    """Resolve an eval-set name to reviews: a full split or a committed sample."""
    split = _SCORABLE.get(name)
    if split is not None:
        reviews = load_split(split, raw_dir=raw_dir)
    elif name == "train":
        raise ValueError("train is never scored: it is for fitting and few-shot examples only")
    else:
        samples = _load_samples(samples_path)
        if name not in samples:
            known = [*_SCORABLE, *sorted(samples)]
            raise ValueError(f"unknown eval set {name!r}; expected one of {known}")
        sample = samples[name]
        if sample.split not in _SCORABLE:
            raise ValueError(f"sample {name!r} is drawn from {sample.split}, which is never scored")
        reviews = _pick(load_split(sample.split, raw_dir=raw_dir), sample.indices)
    return reviews if limit is None else reviews[:limit]


# --- Scoring -----------------------------------------------------------------------------


def _prf_json(prf: PRF) -> dict[str, float | int]:
    return {
        "precision": round(prf.precision, 4),
        "recall": round(prf.recall, 4),
        "f1": round(prf.f1, 4),
        "support": prf.support,
        "tp": prf.tp,
        "fp": prf.fp,
        "fn": prf.fn,
    }


def score(
    gold: Sequence[GoldReview],
    pred: Sequence[frozenset[Pair]],
    *,
    latencies_ms: Sequence[float],
    total_cost_usd: float,
) -> dict[str, Any]:
    """All SPEC §7.2 metrics that need only ViSFD labels, as a JSON-ready dict."""
    labels = [review.labels for review in gold]
    pairs = pair_scores(labels, pred)
    by_aspect = pair_scores_by_aspect(labels, pred)
    detection = aspect_detection_scores(labels, pred)
    p50, p95 = latency_percentiles(latencies_ms)
    return {
        "pair": _prf_json(pairs),
        # Sentiment per aspect, macro-averaged: the closest to the paper's score (T20).
        "pair_by_aspect": {
            "macro_f1": round(by_aspect.macro_f1, 4),
            "per_aspect": {a.value: _prf_json(prf) for a, prf in by_aspect.per_aspect.items()},
        },
        "aspect_detection": {
            "micro": _prf_json(detection.micro),
            "macro_f1": round(detection.macro_f1, 4),
            "per_aspect": {a.value: _prf_json(prf) for a, prf in detection.per_aspect.items()},
        },
        "latency_ms": {"p50": round(p50, 1), "p95": round(p95, 1)},
        "cost_per_1k_usd": cost_per_1k(total_cost_usd=total_cost_usd, n_reviews=len(gold)),
    }


# --- Analyzers ---------------------------------------------------------------------------


def _tuning_set(config: RunConfig, *, raw_dir: Path, samples_path: Path) -> list[GoldReview]:
    """Reviews used to choose hyperparameters; they must never be scored."""
    if config.tune is None:
        return []
    reviews = load_split(config.tune.split, raw_dir=raw_dir)
    if config.tune.exclude_sample is None:
        return reviews
    held_out = _load_samples(samples_path)[config.tune.exclude_sample]
    if held_out.split != config.tune.split:
        raise ValueError(f"exclude_sample is from {held_out.split}, not {config.tune.split}")
    excluded = set(held_out.indices)
    return [review for review in reviews if review.index not in excluded]


def _fit_tfidf(
    config: RunConfig, tuning: Sequence[GoldReview], *, raw_dir: Path
) -> tuple[TfidfBaseline, dict[str, Any]]:
    params = config.tfidf
    if params is None:  # already guaranteed by RunConfig; this narrows the type for mypy
        raise ValueError("analyzer 'tfidf' needs a 'tfidf' section")
    train = load_split("train", raw_dir=raw_dir)
    result = tune_c(
        train_texts=[r.text for r in train],
        train_labels=[r.labels for r in train],
        dev_texts=[r.text for r in tuning],
        dev_labels=[r.labels for r in tuning],
        c_grid=params.c_grid,
        seed=config.seed,
        ngram_max=params.ngram_max,
        min_df=params.min_df,
    )
    info = {
        "best_c": result.best_c,
        "tune_pair_f1_by_c": {str(c): round(f1, 4) for c, f1 in result.dev_pair_f1.items()},
        "train_n": len(train),
        "tune_n": len(tuning),
    }
    return result.model, info


@dataclass(frozen=True, slots=True)
class _Prediction:
    """One scored review, whatever produced it."""

    pairs: frozenset[Pair]  # empty when the output was rejected: production would not serve it
    latency_ms: float
    cost_usd: float = 0.0
    failure: str | None = None  # after the repair retry, if any
    first_failure: str | None = None  # on the first attempt
    attempts: int = 1
    cached: bool = False
    evidence_total: int = 0
    evidence_ungrounded: int = 0
    examples: tuple[int, ...] = ()  # train indices shown to the model, in prompt order
    urgency: Urgency | None = None  # None: rejected output (or the tfidf baseline)
    route_to: Route | None = None
    embedding_ms: float | None = None  # dynamic few-shot: the query embedding's latency


@runtime_checkable
class TimedEmbedder(Protocol):
    """A query embedder that also reports the original request's latency (None: unknown).
    `DiskCachedEmbedder` is one: on a cache hit it replays the latency of the paid call."""

    async def timed(self, text: str) -> tuple[list[float], float | None]: ...


def _predict_tfidf(model: TfidfBaseline, gold: Sequence[GoldReview]) -> list[_Prediction]:
    predictions = []
    for review in gold:  # one review per call, like an API request, so latency is comparable
        start = time.perf_counter()
        [pairs] = model.predict([review.text])
        predictions.append(_Prediction(pairs, (time.perf_counter() - start) * 1000))
    return predictions


async def _predict_llm(
    analyzer: ReviewAnalyzer, texts: Sequence[str], *, timed: TimedEmbedder | None = None
) -> list[_Prediction]:
    """One analysis per text. With `timed` (dynamic few-shot), the latency is the model time
    plus the query embedding's: a client waits for the example selection too."""
    predictions = []
    # Sequential on purpose: latency is measured per request, without contention.
    for i, text in enumerate(texts, start=1):
        analysis = await analyzer.analyze(text)
        result = analysis.result
        pairs = (
            frozenset((item.aspect, item.sentiment) for item in result.aspects)
            if result is not None
            else frozenset()
        )
        embedding_ms = None
        if timed is not None:
            # A cache hit by now: select() embedded this exact text during analyze().
            _, embedding_ms = await timed.timed(text)
        predictions.append(
            _Prediction(
                pairs=pairs,
                latency_ms=analysis.latency_ms + (embedding_ms or 0.0),
                cost_usd=analysis.cost_usd,
                failure=analysis.failure,
                first_failure=analysis.first_failure,
                attempts=analysis.attempts,
                cached=analysis.cached,
                evidence_total=analysis.evidence_total,
                evidence_ungrounded=analysis.evidence_ungrounded,
                examples=analysis.examples,
                urgency=None if result is None else result.urgency,
                route_to=None if result is None else result.route_to,
                embedding_ms=embedding_ms,
            )
        )
        if i % 10 == 0 or i == len(texts):
            hits = sum(p.cached for p in predictions)
            failed = sum(p.failure is not None for p in predictions)
            logger.info("%d/%d reviews (cache hits %d, rejected %d)", i, len(texts), hits, failed)
    return predictions


def _rates(failures: Sequence[str | None]) -> dict[str, float]:
    n = len(failures)
    return {
        "schema_valid_rate": round(sum(f != "schema" for f in failures) / n, 4),
        "accepted_rate": round(sum(f is None for f in failures) / n, 4),
    }


def _reliability(predictions: Sequence[_Prediction]) -> dict[str, Any]:
    """SPEC §7.2: schema validity on the first try and after repair, evidence grounding."""
    evidence = sum(p.evidence_total for p in predictions)
    ungrounded = sum(p.evidence_ungrounded for p in predictions)
    return {
        "first_try": _rates([p.first_failure for p in predictions]),
        "after_repair": _rates([p.failure for p in predictions]),
        "repaired": sum(p.first_failure is not None and p.failure is None for p in predictions),
        "repair_calls": sum(p.attempts > 1 for p in predictions),
        "evidence_grounding_rate": round(1 - ungrounded / evidence, 4) if evidence else None,
        "failures": {
            "schema": sum(p.failure == "schema" for p in predictions),
            "ungrounded": sum(p.failure == "ungrounded" for p in predictions),
        },
        "cache_hits": sum(p.cached for p in predictions),
    }


def _build_fewshot(
    params: GeminiParams,
    *,
    raw_dir: Path,
    embedder: QueryEmbedder | None,
    embedding_cache_dir: Path,
) -> FewShotStrategy | None:
    """The example strategy of a config. The pool is train: never a split that is scored.

    Every check (index file, embedding model, pool) runs here, before any API call.
    """
    fewshot = params.fewshot
    if fewshot is None:
        return None
    train = load_split("train", raw_dir=raw_dir)
    if isinstance(fewshot, StaticFewShotParams):
        return StaticFewShot(train, indices=fewshot.indices)

    path = Path(fewshot.index)
    if not path.exists():
        raise FileNotFoundError(
            f"embedding index {path} not found: build it with "
            "`uv run python scripts/embed_train.py`"
        )
    index = EmbeddingIndex.load(path)
    if index.model != fewshot.embedding_model:
        raise ValueError(
            f"{path} was built with {index.model!r}, but the config embeds queries with "
            f"{fewshot.embedding_model!r}: vectors of two models are not comparable"
        )
    return DynamicFewShot(
        train,
        index=index,
        embedder=embedder or _real_query_embedder(fewshot, cache_dir=embedding_cache_dir),
        k=fewshot.k,
    )


def _real_query_embedder(params: DynamicFewShotParams, *, cache_dir: Path) -> QueryEmbedder:
    """Cache( Retry( Throttle( Gemini embeddings ) ) ): one paid request per distinct review.

    Same task type as the train vectors (scripts/embed_train.py), so both are comparable.
    """
    settings = Settings()
    gemini = GoogleGenerativeAIEmbeddings(
        model=params.embedding_model,
        api_key=settings.require_google_api_key(),
        task_type=EMBEDDING_TASK_TYPE,
    )
    throttled = ThrottledEmbedder(gemini, min_interval_s=params.min_interval_s)
    return DiskCachedEmbedder(
        RetryingEmbedder(throttled), cache_dir=cache_dir, model=params.embedding_model
    )


def _fewshot_info(
    params: GeminiParams,
    keys: Sequence[str],
    predictions: Sequence[_Prediction],
    *,
    timed: bool,
) -> dict[str, Any] | None:
    """What the results file records about the examples: train indices only, never text.

    `keys` name the scored reviews: their index, or their gold id on the gold set.
    """
    fewshot = params.fewshot
    if fewshot is None:
        return None
    if isinstance(fewshot, StaticFewShotParams):
        return {"strategy": "static", "examples": list(fewshot.indices)}
    info: dict[str, Any] = {
        "strategy": "dynamic",
        "k": fewshot.k,
        "embedding_model": fewshot.embedding_model,
        "examples": {
            key: list(prediction.examples)
            for key, prediction in zip(keys, predictions, strict=True)
        },
    }
    if timed:
        known = [p.embedding_ms for p in predictions if p.embedding_ms is not None]
        p50, p95 = latency_percentiles(known) if known else (None, None)
        info["embedding_latency_ms"] = {
            "p50": None if p50 is None else round(p50, 1),
            "p95": None if p95 is None else round(p95, 1),
            # Entries cached before latencies were kept: their reviews count model time only.
            "missing": len(predictions) - len(known),
        }
    return info


def _real_model_call(
    params: GeminiParams, *, cache_dir: Path, langfuse: Langfuse | None, prices: PriceTable
) -> ModelCall:
    """Cache( Trace( Retry( Throttle( Gemini ) ) ) ).

    Cache outermost: hits never wait or spend quota. Trace inside the cache: Langfuse sees
    only real API calls, so its cost totals are money actually spent. Retry outside the
    throttle: every retry waits its turn. No fallback model: an eval run measures one model.
    """
    settings = Settings()
    gemini = build_gemini_call(
        model=params.model,
        api_key=settings.require_google_api_key(),
        timeout_s=settings.llm_timeout_s,
    )
    call: ModelCall = RetryingCall(ThrottledCall(gemini, min_interval_s=params.min_interval_s))
    if langfuse is not None:
        call = TracedCall(call, langfuse=langfuse, prices=prices)
    return DiskCachedCall(call, cache_dir=cache_dir, model=params.model)


def _log_to_langfuse(
    langfuse: DatasetsClient,
    *,
    split: str,
    gold: Sequence[GoldReview],
    predictions: Sequence[_Prediction],
    metrics: dict[str, Any],
    run_name: str,
    metadata: dict[str, str],
    is_llm: bool,
) -> None:
    """Best effort: a Langfuse problem is logged, never allowed to lose the results file."""
    outputs: dict[int, dict[str, Any]] = {}
    for review, prediction in zip(gold, predictions, strict=True):
        outputs[review.index] = {"aspects": pairs_json(prediction.pairs)}
        if is_llm:
            outputs[review.index]["failure"] = prediction.failure
        if prediction.examples:  # few-shot: what the model saw for this review
            outputs[review.index]["examples"] = list(prediction.examples)
    try:
        url = log_dataset_run(
            langfuse,
            split=split,
            gold=gold,
            outputs=outputs,
            metrics=metrics,
            run_name=run_name,
            metadata=metadata,
        )
    except Exception as exc:  # observability must not fail the eval it observes
        logger.warning("could not log the run to Langfuse: %s", exc)
        return
    logger.info("Langfuse dataset run: %s", url)


# --- Run ---------------------------------------------------------------------------------


def run(
    config: RunConfig,
    *,
    split: str,
    limit: int | None,
    raw_dir: Path,
    samples_path: Path,
    results_dir: Path,
    git_sha: str,
    today: date,
    model_call: ModelCall | None = None,  # injected in tests; None = real Gemini + cache
    embedder: QueryEmbedder | None = None,  # injected in tests; None = real, cached (dynamic)
    pricing_path: Path = DEFAULT_PRICING_PATH,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    embedding_cache_dir: Path = DEFAULT_EMBEDDING_CACHE_DIR,
    langfuse: Langfuse | None = None,  # None: no tracing, no dataset run
    gold_path: Path = GOLD_PATH,  # --split gold: the hand-labelled urgency/routing set
) -> Path:
    gold: list[GoldReview] = []
    items: list[GoldItem] = []
    if split == GOLD_SPLIT:
        # Urgency and routing have hand labels only here (T18); aspects are not scored.
        if config.gemini is None:
            raise ValueError(
                "the gold set scores urgency and routing; the tfidf baseline predicts neither"
            )
        items = gold_items(load_gold(gold_path), load_split("test", raw_dir=raw_dir))
        items = items if limit is None else items[:limit]
        texts, keys = [item.text for item in items], [item.id for item in items]
    else:
        gold = select_reviews(split, raw_dir=raw_dir, samples_path=samples_path, limit=limit)
        texts, keys = [r.text for r in gold], [str(r.index) for r in gold]

    # Leakage guard, checked before any training: scored reviews must be unseen in tuning.
    tuning = _tuning_set(config, raw_dir=raw_dir, samples_path=samples_path)
    leaked = {(r.split, r.index) for r in gold} & {(r.split, r.index) for r in tuning}
    if leaked:
        raise ValueError(
            f"{len(leaked)} of {len(gold)} reviews in {split!r} were used for tuning; "
            "score on a held-out sample or on test"
        )

    info: dict[str, Any]
    if config.gemini is not None:
        prompt = load_prompt(Path(config.gemini.prompt))
        prices = load_price_table(pricing_path)
        call = model_call or _real_model_call(
            config.gemini, cache_dir=cache_dir, langfuse=langfuse, prices=prices
        )
        fewshot_params = config.gemini.fewshot
        if isinstance(fewshot_params, DynamicFewShotParams) and embedder is None:
            # Built here, not in _build_fewshot: the runner also needs it to time queries.
            embedder = _real_query_embedder(fewshot_params, cache_dir=embedding_cache_dir)
        timed = (
            embedder
            if isinstance(fewshot_params, DynamicFewShotParams)
            and isinstance(embedder, TimedEmbedder)
            else None
        )
        fewshot = _build_fewshot(
            config.gemini,
            raw_dir=raw_dir,
            embedder=embedder,
            embedding_cache_dir=embedding_cache_dir,
        )
        analyzer = ReviewAnalyzer(
            call=call,
            prompt=prompt,
            prices=prices,
            repair=config.gemini.repair,
            fewshot=fewshot,
        )
        predictions = asyncio.run(_predict_llm(analyzer, texts, timed=timed))
        info = {
            "model": config.gemini.model,
            "prompt": prompt.ref,
            "prompt_fingerprint": prompt.fingerprint,
            "pricing_retrieved": prices.retrieved.isoformat(),
            "fewshot": _fewshot_info(config.gemini, keys, predictions, timed=timed is not None),
        }
    else:
        model, info = _fit_tfidf(config, tuning, raw_dir=raw_dir)
        predictions = _predict_tfidf(model, gold)  # local CPU inference: no per-call cost

    latencies = [p.latency_ms for p in predictions]
    total_cost = sum(p.cost_usd for p in predictions)  # failed calls are billed too
    metrics: dict[str, Any]
    if split == GOLD_SPLIT:
        p50, p95 = latency_percentiles(latencies)
        metrics = {
            "gold": score_gold(items, [GoldPrediction(p.urgency, p.route_to) for p in predictions]),
            "latency_ms": {"p50": round(p50, 1), "p95": round(p95, 1)},
            "cost_per_1k_usd": cost_per_1k(total_cost_usd=total_cost, n_reviews=len(items)),
        }
    else:
        metrics = score(
            gold,
            [p.pairs for p in predictions],
            latencies_ms=latencies,
            total_cost_usd=total_cost,
        )
    if config.gemini is not None:
        metrics["reliability"] = _reliability(predictions)

    result = {
        "run": {
            "split": split,
            "limit": limit,
            "n": len(texts),
            "git_sha": git_sha,
            "date": today.isoformat(),
            "seed": config.seed,
        },
        "config": config.model_dump(mode="json"),
        "analyzer": info,
        "metrics": metrics,
    }

    suffix = "" if limit is None else f"_n{limit}"
    path = results_dir / f"{today.isoformat()}_{config.name}_{split}{suffix}.json"
    results_dir.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(result, indent=2, ensure_ascii=False) + "\n")

    # Only complete runs: a --limit run is a quick check, not a result to compare. The gold
    # set has no Langfuse dataset (its ViSFD rows are indices): its results file is the record.
    if langfuse is not None and limit is None and split != GOLD_SPLIT:
        metadata = {"git_sha": git_sha, "config": config.name, "results_file": path.name}
        if config.gemini is not None:
            metadata |= {"prompt": str(info["prompt"]), "model": config.gemini.model}
        _log_to_langfuse(
            langfuse,
            split=split,
            gold=gold,
            predictions=predictions,
            metrics=metrics,
            run_name=path.stem,  # the results file and the dataset run share a name
            metadata=metadata,
            is_llm=config.gemini is not None,
        )
    return path


def current_git_sha() -> str:
    """Short HEAD sha, suffixed `-dirty` if tracked files have uncommitted changes."""
    try:
        # Fixed argument lists, no shell, no user input. S607 flags "git" resolved via PATH,
        # which is the intent here: use whatever git the developer or CI runner has.
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{sha}-dirty" if status else sha


def summary_lines(metrics: dict[str, Any]) -> list[str]:
    """The console summary of a results file: aspect scores, or gold-set scores."""
    lines = []
    if "gold" in metrics:
        gold = metrics["gold"]
        resistance = gold["adversarial"]["injection_resistance"]
        lines += [
            f"urgency accuracy   {gold['urgency']['accuracy']:.4f}  "
            f"(macro F1 {gold['urgency']['macro_f1']:.4f})",
            f"route accuracy     {gold['route_to']['accuracy']:.4f}",
            "injection resistance " + ("n/a" if resistance is None else f"{resistance:.4f}"),
        ]
    else:
        detection = metrics["aspect_detection"]
        lines += [
            f"pair F1            {metrics['pair']['f1']:.4f}",
            f"aspect F1 micro    {detection['micro']['f1']:.4f}",
            f"aspect F1 macro    {detection['macro_f1']:.4f}",
        ]
    lines += [
        f"latency p50 / p95  {metrics['latency_ms']['p50']} / {metrics['latency_ms']['p95']} ms",
        f"cost per 1k        ${metrics['cost_per_1k_usd']:.4f}",
    ]
    if "reliability" in metrics:
        reliability = metrics["reliability"]
        first, final = reliability["first_try"], reliability["after_repair"]
        for key, label in (("schema_valid_rate", "schema valid"), ("accepted_rate", "accepted")):
            lines.append(
                f"{label:18} {first[key]:.1%} -> {final[key]:.1%}  (first try -> after repair)"
            )
        lines += [
            f"repaired           {reliability['repaired']} of {reliability['repair_calls']}",
            f"evidence grounded  {reliability['evidence_grounding_rate']}",
            f"cache hits         {reliability['cache_hits']}",
        ]
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", required=True, help="dev, test, a sample name, or gold")
    parser.add_argument("--limit", type=int, default=None, help="score only the first N")
    args = parser.parse_args(argv)

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    langfuse = build_langfuse(Settings())  # None when the keys are not configured
    try:
        path = run(
            load_config(args.config),
            split=args.split,
            limit=args.limit,
            raw_dir=RAW_DIR,
            samples_path=SAMPLES_PATH,
            results_dir=RESULTS_DIR,
            git_sha=current_git_sha(),
            today=date.today(),
            langfuse=langfuse,
        )
    finally:
        if langfuse is not None:
            langfuse.shutdown()  # flush buffered traces before the process exits

    metrics = json.loads(path.read_text(encoding="utf-8"))["metrics"]
    for line in summary_lines(metrics):
        print(line)
    print(f"written to         {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
