"""Choose the production config with the pre-registered rule of SPEC §7.3 (T19).

Usage:
    uv run python -m evals.select            # prints the table, writes evals/baseline.json

"Choose the config with the highest pair F1 among those with p95 latency <= 3 s and cost
<= 2x the cheapest LLM config. Ties go to the cheaper config." The rule was written before
any result was seen; this module only applies it, to the latest complete `test_500` run of
each of the six LLM configs of SPEC §7.1. The TF-IDF baseline is not a candidate: the
production service needs urgency and routing, which it does not predict.

evals/baseline.json is generated here and never edited by hand: the CI gate (T22) compares
new runs against it.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

RESULTS_DIR = Path("evals/results")
BASELINE_PATH = Path("evals/baseline.json")
SPLIT = "test_500"

# SPEC §7.1: the six LLM configs, in matrix order.
MATRIX = (
    "zeroshot_31",
    "zeroshot_35",
    "fewshot_static_31",
    "fewshot_static_35",
    "fewshot_dynamic_31",
    "fewshot_dynamic_35",
)
MAX_P95_MS = 3000
MAX_COST_RATIO = 2


@dataclass(frozen=True, slots=True)
class Candidate:
    name: str
    results_file: str
    pair_f1: float
    p95_ms: float
    cost_per_1k_usd: float


@dataclass(frozen=True, slots=True)
class Selection:
    winner: Candidate
    cheapest_cost_per_1k_usd: float
    candidates: tuple[Candidate, ...]
    reasons: dict[str, str]  # why each ineligible config was left out


def load_candidates(results_dir: Path = RESULTS_DIR, *, split: str = SPLIT) -> list[Candidate]:
    """The latest complete run on `split` of every config in MATRIX; all six are required."""
    latest: dict[str, tuple[str, Path]] = {}
    for path in results_dir.glob(f"*_{split}*.json"):
        result = json.loads(path.read_text(encoding="utf-8"))
        run, config = result["run"], result["config"]
        if run["split"] != split or run["limit"] is not None or config["name"] not in MATRIX:
            continue  # another split, a partial --limit run, or not an LLM config
        day = run["date"]
        if config["name"] not in latest or day > latest[config["name"]][0]:
            latest[config["name"]] = (day, path)

    candidates = []
    for name in MATRIX:
        if name not in latest:
            raise ValueError(f"no {split} result for {name}: run every config of the matrix")
        path = latest[name][1]
        metrics = json.loads(path.read_text(encoding="utf-8"))["metrics"]
        candidates.append(
            Candidate(
                name=name,
                results_file=path.name,
                pair_f1=float(metrics["pair"]["f1"]),
                p95_ms=float(metrics["latency_ms"]["p95"]),
                cost_per_1k_usd=float(metrics["cost_per_1k_usd"]),
            )
        )
    return candidates


def _money(value: float) -> str:
    return f"${value:.2f}/1k"


def select(candidates: Sequence[Candidate]) -> Selection:
    """Apply SPEC §7.3. Raises ValueError when no config meets both limits."""
    # The cheapest of ALL LLM configs, eligible or not: that is what the rule says.
    cheapest = min(c.cost_per_1k_usd for c in candidates)
    reasons: dict[str, str] = {}
    for c in candidates:
        if c.p95_ms > MAX_P95_MS:
            reasons[c.name] = f"p95 {c.p95_ms:g} ms > {MAX_P95_MS} ms"
        elif c.cost_per_1k_usd > MAX_COST_RATIO * cheapest:
            reasons[c.name] = (
                f"cost {_money(c.cost_per_1k_usd)} > {MAX_COST_RATIO} x {_money(cheapest)}"
            )
    eligible = [c for c in candidates if c.name not in reasons]
    if not eligible:
        raise ValueError(
            f"no config meets p95 <= {MAX_P95_MS} ms and cost <= {MAX_COST_RATIO} x cheapest"
        )
    # Highest pair F1; on a tie, the cheaper config.
    winner = min(eligible, key=lambda c: (-c.pair_f1, c.cost_per_1k_usd))
    return Selection(winner, cheapest, tuple(candidates), reasons)


def baseline_payload(selection: Selection, *, split: str = SPLIT) -> dict[str, Any]:
    """The content of evals/baseline.json: the winner, the rule, and every candidate."""
    winner = selection.winner

    def metrics(c: Candidate) -> dict[str, float]:
        return {"pair_f1": c.pair_f1, "p95_ms": c.p95_ms, "cost_per_1k_usd": c.cost_per_1k_usd}

    return {
        "selected_by": "SPEC §7.3 (evals/select.py)",
        "split": split,
        "config": winner.name,
        "config_file": f"evals/configs/{winner.name}.yaml",
        "results_file": f"{RESULTS_DIR.as_posix()}/{winner.results_file}",
        "metrics": metrics(winner),
        "rule": {
            "text": "highest pair F1 among configs with p95 <= 3 s and cost <= 2x the "
            "cheapest LLM config; ties go to the cheaper config",
            "max_p95_ms": MAX_P95_MS,
            "max_cost_ratio": MAX_COST_RATIO,
            "cheapest_cost_per_1k_usd": selection.cheapest_cost_per_1k_usd,
        },
        "candidates": {
            c.name: {
                **metrics(c),
                "eligible": c.name not in selection.reasons,
                "reason": selection.reasons.get(c.name),
            }
            for c in selection.candidates
        },
    }


def _table(selection: Selection) -> str:
    lines = [f"{'config':<20}{'pair F1':>9}{'p95 ms':>9}{'$/1k':>7}  verdict"]
    for c in sorted(selection.candidates, key=lambda c: -c.pair_f1):
        verdict = "WINNER" if c is selection.winner else selection.reasons.get(c.name, "eligible")
        lines.append(
            f"{c.name:<20}{c.pair_f1:>9.4f}{c.p95_ms:>9.0f}{c.cost_per_1k_usd:>7.2f}  {verdict}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--out", type=Path, default=BASELINE_PATH)
    args = parser.parse_args(argv)

    selection = select(load_candidates(args.results_dir))
    print(_table(selection))
    payload = baseline_payload(selection)
    # ensure_ascii=False: "§", not "§"; the file is read in pull requests.
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    args.out.write_text(text, encoding="utf-8", newline="\n")
    print(f"\nwrote {args.out}: {selection.winner.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
