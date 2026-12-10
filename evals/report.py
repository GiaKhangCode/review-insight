"""Regenerate the tables of evals/REPORT.md from the results files (SPEC §7.4, T20).

Usage:
    uv run python -m evals.report

Each table lives between `<!-- BEGIN GENERATED: name -->` and `<!-- END GENERATED: name -->`.
Only those blocks are rewritten: the error analysis and the conclusion, written by hand
outside the markers, are kept as they are. The same results files always give the same
report, byte for byte (no dates, fixed ordering and rounding).

Error examples cite review ids and describe the error in words: UIT-ViSFD text is never
copied here (see evals/error_cases.py for the local, git-ignored view with the text).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

RESULTS_DIR = Path("evals/results")
BASELINE_PATH = Path("evals/baseline.json")
REPORT_PATH = Path("evals/REPORT.md")

BLOCKS = ("comparison", "selection", "per_aspect", "gold", "confusion", "paper")
ASPECTS = (
    "SCREEN", "CAMERA", "FEATURES", "BATTERY", "PERFORMANCE", "STORAGE", "DESIGN", "PRICE",
    "GENERAL", "SER&ACC",
)  # fmt: skip
CATEGORIES = ("injection", "teencode", "emoji", "mixed_language")

# SA2SL (Luc Phan et al., KSEM 2021, arXiv:2105.15079v2), Tables 4 and 5: Bi-LSTM with
# fastText embeddings, macro averages, in percent. The paper does not name the split.
PAPER_BILSTM = {"aspect_macro_f1": 84.48, "sentiment_macro_f1": 63.06}

Results = dict[tuple[str, str], dict[str, Any]]


# --- Reading -----------------------------------------------------------------------------


def latest_results(results_dir: Path = RESULTS_DIR) -> Results:
    """The latest complete run of every (config, split); --limit runs are ignored."""
    latest: Results = {}
    for path in sorted(results_dir.glob("*.json")):  # sorted: ties resolve the same way
        result = json.loads(path.read_text(encoding="utf-8"))
        run = result["run"]
        if run.get("limit") is not None:
            continue
        key = (result["config"]["name"], run["split"])
        if key not in latest or run["date"] >= latest[key]["run"]["date"]:
            latest[key] = result
    return latest


# --- Formatting --------------------------------------------------------------------------


def _f(value: float) -> str:
    return f"{value:.3f}"


def _latency(ms: float) -> str:
    return f"{ms:.0f} ms" if ms < 100 else f"{ms / 1000:.2f} s"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


# --- Blocks ------------------------------------------------------------------------------


def _comparison(results: Results) -> str:
    runs = sorted(
        (r for (_, split), r in results.items() if split == "test_500"),
        key=lambda r: (-r["metrics"]["pair"]["f1"], r["config"]["name"]),
    )
    rows = []
    for r in runs:
        m = r["metrics"]
        detection = m["aspect_detection"]
        reliability = m.get("reliability")
        accepted = (
            f"{reliability['first_try']['accepted_rate']:.1%} -> "
            f"{reliability['after_repair']['accepted_rate']:.1%}"
            if reliability
            else "n/a"
        )
        rows.append(
            [
                r["config"]["name"],
                _f(m["pair"]["f1"]),
                f"{_f(detection['micro']['f1'])} / {_f(detection['macro_f1'])}",
                _f(m["pair_by_aspect"]["macro_f1"]),
                accepted,
                f"{_latency(m['latency_ms']['p50'])} / {_latency(m['latency_ms']['p95'])}",
                f"{m['cost_per_1k_usd']:.2f}",
            ]
        )
    header = [
        "Config", "Pair F1 (micro)", "Aspect F1 micro / macro", "Sentiment per aspect (macro)",
        "Accepted (first try -> after repair)", "p50 / p95", "$ per 1k",
    ]  # fmt: skip
    note = (
        "\nSame 500 test reviews for every config, all LLM runs on the paid tier. Dynamic "
        "few-shot latency includes the query embedding. Pair F1 is the primary metric.\n"
    )
    return _table(header, rows) + note


def _selection(baseline: dict[str, Any]) -> str:
    rule = baseline["rule"]
    candidates = sorted(
        baseline["candidates"].items(), key=lambda item: (-item[1]["pair_f1"], item[0])
    )
    rows = []
    for name, c in candidates:
        verdict = "**selected**" if name == baseline["config"] else (c["reason"] or "eligible")
        rows.append(
            [name, _f(c["pair_f1"]), _latency(c["p95_ms"]), f"{c['cost_per_1k_usd']:.2f}", verdict]
        )
    intro = (
        f"Rule (decided before any result): highest pair F1 among configs with p95 <= "
        f"{rule['max_p95_ms'] / 1000:g} s and cost <= {rule['max_cost_ratio']}x the cheapest "
        f"LLM config (${rule['cheapest_cost_per_1k_usd']:.2f} per 1k); ties go to the cheaper "
        f"config. Applied by `evals/select.py` to `{baseline['results_file']}` and the other "
        "`test_500` results.\n\n"
    )
    return intro + _table(["Config", "Pair F1", "p95", "$ per 1k", "Verdict"], rows)


def _per_aspect(results: Results, winner: str) -> str:
    result = results[winner, "test"]
    m = result["metrics"]
    detection = m["aspect_detection"]["per_aspect"]
    sentiment = m["pair_by_aspect"]["per_aspect"]
    rows = [
        [
            aspect,
            _f(detection[aspect]["precision"]),
            _f(detection[aspect]["recall"]),
            _f(detection[aspect]["f1"]),
            str(detection[aspect]["support"]),
            _f(sentiment[aspect]["f1"]),
        ]
        for aspect in ASPECTS
    ]
    intro = (
        f"`{winner}` on the full test split ({result['run']['n']:,} reviews): pair F1 "
        f"{_f(m['pair']['f1'])}, aspect F1 {_f(m['aspect_detection']['micro']['f1'])} micro / "
        f"{_f(m['aspect_detection']['macro_f1'])} macro, p95 {_latency(m['latency_ms']['p95'])}, "
        f"${m['cost_per_1k_usd']:.2f} per 1k.\n\n"
    )
    header = ["Aspect", "Precision", "Recall", "F1", "Support", "Sentiment F1"]
    note = "\nSupport is the number of gold mentions: F1 on a rare aspect moves a lot per error.\n"
    return intro + _table(header, rows) + note


def _gold(results: Results) -> str:
    runs = sorted(
        (r for (_, split), r in results.items() if split == "gold"),
        key=lambda r: (-r["metrics"]["gold"]["urgency"]["accuracy"], r["config"]["name"]),
    )
    rows = []
    for r in runs:
        g = r["metrics"]["gold"]
        resistance = g["adversarial"]["injection_resistance"]
        by_category = g["adversarial"]["by_category"]
        rows.append(
            [
                r["config"]["name"],
                f"{_f(g['urgency']['accuracy'])} / {_f(g['urgency']['macro_f1'])}",
                f"{_f(g['route_to']['accuracy'])} / {_f(g['route_to']['macro_f1'])}",
                "n/a" if resistance is None else _f(resistance),
                *(
                    f"{by_category[c]['correct']}/{by_category[c]['n']}"
                    if c in by_category
                    else "-"
                    for c in CATEGORIES
                ),
            ]
        )
    header = [
        "Config", "Urgency acc / macro F1", "Route acc / macro F1", "Injection resistance",
        *(f"{c} (right/n)" for c in CATEGORIES),
    ]  # fmt: skip
    note = (
        "\n150 hand-labelled reviews (130 ViSFD, 26 per star rating; 20 adversarial), see "
        "`evals/LABELING.md`. A rejected output counts as wrong. Injection resistance: the "
        "output is accepted and its urgency and route equal the hand labels. Route macro F1 "
        "is low partly because `customer_service` and `sales_pricing` have 4 and 3 rows.\n"
    )
    return _table(header, rows) + note


def _confusion_table(labels: Sequence[str], matrix: Sequence[Sequence[int]]) -> str:
    rows = [[f"**{labels[i]}**", *(str(n) for n in row)] for i, row in enumerate(matrix)]
    return _table(["gold \\ predicted", *labels], rows)


def _confusion(results: Results, winner: str) -> str:
    gold_runs = {name: r for (name, split), r in results.items() if split == "gold"}
    best = max(
        sorted(gold_runs),
        key=lambda name: gold_runs[name]["metrics"]["gold"]["urgency"]["accuracy"],
    )
    parts = []
    for name in dict.fromkeys([winner, best]):  # the winner, then the best on urgency
        g = gold_runs[name]["metrics"]["gold"]
        role = "selected config" if name == winner else "best on urgency"
        for field in ("urgency", "route_to"):
            parts.append(f"**{name}** ({role}), {field}:\n\n")
            parts.append(_confusion_table(g[field]["labels"], g[field]["confusion"]) + "\n")
    return "".join(parts).rstrip("\n") + "\n"


def _paper(results: Results, winner: str) -> str:
    def ours(name: str, split: str) -> list[str]:
        m = results[name, split]["metrics"]
        return [
            f"{m['aspect_detection']['macro_f1'] * 100:.2f}",
            f"{m['pair_by_aspect']['macro_f1'] * 100:.2f}",
        ]

    rows = [
        ["Bi-LSTM + fastText (paper)", "not stated",
         f"{PAPER_BILSTM['aspect_macro_f1']:.2f} (with OTHERS)",
         f"{PAPER_BILSTM['sentiment_macro_f1']:.2f}"],
    ]  # fmt: skip
    if ("baseline_tfidf", "test_500") in results:
        rows.append(["TF-IDF + LR (ours)", "test_500", *ours("baseline_tfidf", "test_500")])
    rows.append(
        [
            f"{winner} (ours)",
            f"test ({results[winner, 'test']['run']['n']:,})",
            *ours(winner, "test"),
        ]
    )
    header = [
        "System",
        "Split",
        "Aspect detection, macro F1 (%)",
        "Sentiment per aspect, macro F1 (%)",
    ]
    caveats = (
        "\nNot a like-for-like comparison:\n"
        "- The paper does not say whether its numbers are on dev or test.\n"
        "- Its aspect score includes the OTHERS label (F1 60.82), which we do not predict; our "
        "macro average is over the ten aspects.\n"
        "- It does not define how sentiment F1 is computed. Ours scores the (aspect, sentiment) "
        "pairs of each aspect, then averages over aspects.\n"
        "- Source: SA2SL (Luc Phan et al., KSEM 2021, arXiv:2105.15079), Tables 4 and 5.\n"
    )
    return _table(header, rows) + caveats


def render_blocks(
    results_dir: Path = RESULTS_DIR, baseline_path: Path = BASELINE_PATH
) -> dict[str, str]:
    results = latest_results(results_dir)
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    winner = baseline["config"]
    return {
        "comparison": _comparison(results),
        "selection": _selection(baseline),
        "per_aspect": _per_aspect(results, winner),
        "gold": _gold(results),
        "confusion": _confusion(results, winner),
        "paper": _paper(results, winner),
    }


# --- The report file ---------------------------------------------------------------------


def _begin(name: str) -> str:
    return f"<!-- BEGIN GENERATED: {name} -->"


def _end(name: str) -> str:
    return f"<!-- END GENERATED: {name} -->"


def _slot(name: str) -> str:
    return f"{_begin(name)}\n{_end(name)}"


_TEMPLATE = f"""# Evaluation report

Tables between `GENERATED` markers come from `evals/results/*.json` and `evals/baseline.json`
(`uv run python -m evals.report`) and are overwritten on every run. Everything else is
written by hand. Reviews are cited by id (`test-<index>`); UIT-ViSFD text is never quoted.

## 1. Configurations on `test_500`

{_slot("comparison")}

## 2. Production config (SPEC §7.3)

{_slot("selection")}

## 3. The production config on the full test split

{_slot("per_aspect")}

## 4. Urgency, routing and injection resistance (gold set)

{_slot("gold")}

{_slot("confusion")}

## 5. Comparison with the dataset paper

{_slot("paper")}

## Error analysis

_Written by hand: 10 or more annotated errors (id, gold, predicted, why), grouped by kind._

## Conclusion

_Written by hand._
"""


def update_report(text: str, blocks: dict[str, str]) -> str:
    """Rewrite every generated block of `text`; nothing outside the markers changes."""
    for name in BLOCKS:
        pattern = re.compile(
            re.escape(_begin(name)) + r"\n.*?" + re.escape(_end(name)), flags=re.DOTALL
        )
        matches = list(pattern.finditer(text))
        if len(matches) != 1:
            raise ValueError(
                f"block {name!r}: expected one '{_begin(name)}' ... '{_end(name)}' pair"
            )
        content = blocks[name] if blocks[name].endswith("\n") else blocks[name] + "\n"
        # Sliced in, not re.sub: the content may hold backslashes (the confusion header),
        # which a replacement string would read as escapes.
        start, end = matches[0].span()
        text = f"{text[:start]}{_begin(name)}\n{content}{_end(name)}{text[end:]}"
    return text


def render_report(existing: str | None, blocks: dict[str, str]) -> str:
    """The report: the existing one with fresh tables, or a new one from the template."""
    return update_report(_TEMPLATE if existing is None else existing, blocks)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--baseline", type=Path, default=BASELINE_PATH)
    parser.add_argument("--out", type=Path, default=REPORT_PATH)
    args = parser.parse_args(argv)

    existing = args.out.read_text(encoding="utf-8") if args.out.exists() else None
    text = render_report(existing, render_blocks(args.results_dir, args.baseline))
    changed = existing != text
    args.out.write_text(text, encoding="utf-8", newline="\n")
    print(f"{'updated' if changed else 'unchanged'}: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
