"""List the wrong answers of an eval run, with their text, for the error analysis (T20).

Usage (as a module, so `evals` is importable):
    uv run python -m evals.error_cases --config evals/configs/fewshot_dynamic_35.yaml --split test
    uv run python -m evals.error_cases --config evals/configs/fewshot_dynamic_35.yaml --split gold

Writes data/error_cases/<config>_<split>.md. Two guarantees:
- **No API call.** Every answer and query embedding is replayed from evals/.cache/; a review
  that is not cached stops the tool (CacheMiss) instead of being requested.
- **Local only.** The cases quote UIT-ViSFD text, which must not be redistributed, so the
  file can only be written under data/ (git-ignored). evals/REPORT.md cites review ids and
  describes the errors in words.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.messages import BaseMessage

from evals.gold import load_gold
from evals.gold_eval import GoldItem, gold_items
from evals.metrics import Pair
from evals.model_cache import (
    DEFAULT_CACHE_DIR,
    DEFAULT_EMBEDDING_CACHE_DIR,
    DiskCachedCall,
    DiskCachedEmbedder,
)
from evals.run import (
    GOLD_SPLIT,
    RAW_DIR,
    SAMPLES_PATH,
    DynamicFewShotParams,
    _build_fewshot,
    load_config,
    select_reviews,
)
from review_insight.data.visfd import load_split
from review_insight.domain.enums import Aspect, Route, Sentiment, Urgency
from review_insight.llm.analyzer import Analysis, ModelCall, RawCall, ReviewAnalyzer
from review_insight.llm.fewshot import FewShotUnavailable, QueryEmbedder
from review_insight.llm.pricing import load_price_table
from review_insight.llm.prompts import load_prompt

DATA_DIR = Path("data")
OUT_DIR = DATA_DIR / "error_cases"


class CacheMiss(RuntimeError):  # noqa: N818 - reads as the state, like LLMUnavailable
    """An answer the tool would have to pay for: it is never requested."""


# --- Cache only --------------------------------------------------------------------------


class _NoModelCall:
    async def __call__(self, messages: Sequence[BaseMessage]) -> RawCall:
        raise CacheMiss("this answer is not in the cache: run evals.run first (it pays once)")


class _NoEmbedder:
    async def aembed_query(self, text: str) -> list[float]:
        raise CacheMiss("this query embedding is not in the cache: run evals.run first")


def cache_only_call(*, model: str, cache_dir: Path = DEFAULT_CACHE_DIR) -> ModelCall:
    """Replays cached answers; anything else raises CacheMiss. No API client exists here."""
    return DiskCachedCall(_NoModelCall(), cache_dir=cache_dir, model=model)


def cache_only_embedder(
    *, model: str, cache_dir: Path = DEFAULT_EMBEDDING_CACHE_DIR
) -> QueryEmbedder:
    return DiskCachedEmbedder(_NoEmbedder(), cache_dir=cache_dir, model=model)


def check_private_path(path: Path, *, data_dir: Path = DATA_DIR) -> None:
    """Refuse any path outside data/: resolved first, so `data/../evals` cannot slip out."""
    if not path.resolve().is_relative_to(data_dir.resolve()):
        raise ValueError(
            f"{path}: error cases quote UIT-ViSFD text, so they are written under data/ "
            "(git-ignored), never where git could track them"
        )


# --- What went wrong ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AspectErrors:
    missed: list[Pair] = field(default_factory=list)  # in gold, not answered
    invented: list[Pair] = field(default_factory=list)  # answered, aspect not in gold
    wrong_sentiment: list[tuple[Aspect, Sentiment, Sentiment]] = field(default_factory=list)

    @property
    def none(self) -> bool:
        return not (self.missed or self.invented or self.wrong_sentiment)


def aspect_errors(gold: frozenset[Pair], pred: frozenset[Pair]) -> AspectErrors:
    gold_by_aspect, pred_by_aspect = dict(gold), dict(pred)  # one sentiment per aspect
    order = list(Aspect)
    return AspectErrors(
        missed=sorted(
            ((a, s) for a, s in gold if a not in pred_by_aspect), key=lambda p: order.index(p[0])
        ),
        invented=sorted(
            ((a, s) for a, s in pred if a not in gold_by_aspect), key=lambda p: order.index(p[0])
        ),
        wrong_sentiment=[
            (a, gold_by_aspect[a], pred_by_aspect[a])
            for a in order
            if a in gold_by_aspect
            and a in pred_by_aspect
            and gold_by_aspect[a] != pred_by_aspect[a]
        ],
    )


# --- Rendering ---------------------------------------------------------------------------


def _quote(text: str) -> str:
    return "\n".join(f"> {line}" for line in text.splitlines() or [""])


def _pairs(pairs: Sequence[Pair] | frozenset[Pair]) -> str:
    order = list(Aspect)
    items = sorted(pairs, key=lambda p: order.index(p[0]))
    return ", ".join(f"{a.value} {s.value}" for a, s in items) or "(none)"


def render_aspect_case(
    review_id: str,
    *,
    n_star: int,
    text: str,
    gold: frozenset[Pair],
    pred: frozenset[Pair],
    evidence: dict[Aspect, str],
    failure: str | None,
) -> str:
    errors = aspect_errors(gold, pred)
    lines = [f"### {review_id} ({n_star} stars)", "", _quote(text), ""]
    lines += [f"- gold: {_pairs(gold)}", f"- predicted: {_pairs(pred)}"]
    if failure is not None:
        lines.append(f"- rejected ({failure}): production would not serve an answer")
    lines += [
        f"- wrong sentiment: {a.value} {g.value} -> {p.value}" for a, g, p in errors.wrong_sentiment
    ]
    lines += [f"- invented: {a.value} {s.value}" for a, s in errors.invented]
    lines += [f"- missed: {a.value} {s.value}" for a, s in errors.missed]
    if evidence:
        lines += ["", "evidence:"]
        order = list(Aspect)
        for aspect in sorted(evidence, key=order.index):
            sentiment = dict(pred).get(aspect)
            label = f"{aspect.value} {sentiment.value}" if sentiment else aspect.value
            lines.append(f'- {label}: "{evidence[aspect]}"')
    return "\n".join(lines) + "\n"


def render_gold_case(item: GoldItem, *, urgency: Urgency | None, route_to: Route | None) -> str:
    def shown(value: Urgency | Route | None) -> str:
        return "rejected" if value is None else value.value

    origin = item.source if item.category is None else f"{item.source}, {item.category}"
    return (
        "\n".join(
            [
                f"### {item.id} ({origin})",
                "",
                _quote(item.text),
                "",
                f"- urgency: {item.urgency.value} -> {shown(urgency)}",
                f"- route_to: {item.route_to.value} -> {shown(route_to)}",
            ]
        )
        + "\n"
    )


# --- Command line ------------------------------------------------------------------------


def _pred_pairs(analysis: Analysis) -> frozenset[Pair]:
    if analysis.result is None:
        return frozenset()
    return frozenset((item.aspect, item.sentiment) for item in analysis.result.aspects)


async def _cases(analyzer: ReviewAnalyzer, split: str) -> tuple[int, list[str]]:
    cases: list[str] = []
    if split == GOLD_SPLIT:
        items = gold_items(load_gold(), load_split("test", raw_dir=RAW_DIR))
        for item in items:
            analysis = await analyzer.analyze(item.text)
            result = analysis.result
            urgency = None if result is None else result.urgency
            route = None if result is None else result.route_to
            if (urgency, route) != (item.urgency, item.route_to):
                cases.append(render_gold_case(item, urgency=urgency, route_to=route))
        return len(items), cases

    reviews = select_reviews(split, raw_dir=RAW_DIR, samples_path=SAMPLES_PATH)
    for review in reviews:
        analysis = await analyzer.analyze(review.text)
        pred = _pred_pairs(analysis)
        gold = frozenset(review.labels)
        if analysis.failure is None and aspect_errors(gold, pred).none:
            continue
        evidence = (
            {item.aspect: item.evidence for item in analysis.result.aspects}
            if analysis.result is not None
            else {}
        )
        cases.append(
            render_aspect_case(
                f"{review.split}-{review.index}",
                n_star=review.n_star,
                text=review.text,
                gold=gold,
                pred=pred,
                evidence=evidence,
                failure=analysis.failure,
            )
        )
    return len(reviews), cases


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", required=True, help="test, test_500, ... or gold")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    if config.gemini is None:
        parser.error("error cases come from an LLM config")
    out = args.out or OUT_DIR / f"{config.name}_{args.split}.md"
    check_private_path(out)

    params = config.gemini
    embedder = (
        cache_only_embedder(model=params.fewshot.embedding_model)
        if isinstance(params.fewshot, DynamicFewShotParams)
        else None
    )
    analyzer = ReviewAnalyzer(
        call=cache_only_call(model=params.model),
        prompt=load_prompt(Path(params.prompt)),
        prices=load_price_table(),
        repair=params.repair,
        fewshot=_build_fewshot(
            params,
            raw_dir=RAW_DIR,
            embedder=embedder,
            embedding_cache_dir=DEFAULT_EMBEDDING_CACHE_DIR,
        ),
    )
    try:
        n, cases = asyncio.run(_cases(analyzer, args.split))
    except (CacheMiss, FewShotUnavailable) as exc:
        sys.exit(f"stopped, nothing requested: {exc}")

    header = [
        f"# Error cases: {config.name} on {args.split}",
        "",
        "LOCAL ONLY: quotes UIT-ViSFD text, which must not be redistributed. Do not commit,",
        "do not paste into evals/REPORT.md (cite the id and describe the error instead).",
        "",
        f"{len(cases)} of {n} reviews have an error.",
        "",
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    # Cases end with a newline: joining them with one more leaves a blank line between them.
    body = "\n".join(header) + "\n" + "\n".join(cases)
    out.write_text(body, encoding="utf-8", newline="\n")
    print(f"{len(cases)} of {n} reviews have an error -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
