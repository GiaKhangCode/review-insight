"""evals/report.py: evals/REPORT.md regenerated from the results files (T20).

Generated tables live between `<!-- BEGIN GENERATED: name -->` and `<!-- END GENERATED: name -->`
markers; everything else (the error analysis, the conclusion) is written by hand and must
survive every regeneration. The same results always give the same report, byte for byte.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from evals.report import (
    BLOCKS,
    PAPER_BILSTM,
    latest_results,
    render_blocks,
    render_report,
    update_report,
)

LLM = ("zeroshot_31", "fewshot_dynamic_35")


def _metrics(f1: float, *, llm: bool = True) -> dict[str, Any]:
    scores = {"precision": 0.9, "recall": 0.8, "f1": f1, "support": 10, "tp": 8, "fp": 1, "fn": 2}
    per_aspect = {
        aspect: scores
        for aspect in ("SCREEN", "CAMERA", "FEATURES", "BATTERY", "PERFORMANCE", "STORAGE",
                       "DESIGN", "PRICE", "GENERAL", "SER&ACC")
    }  # fmt: skip
    metrics: dict[str, Any] = {
        "pair": {"f1": f1},
        "pair_by_aspect": {"macro_f1": f1 - 0.1, "per_aspect": per_aspect},
        "aspect_detection": {"micro": {"f1": f1 + 0.05}, "macro_f1": f1, "per_aspect": per_aspect},
        "latency_ms": {"p50": 1000.0, "p95": 2000.0},
        "cost_per_1k_usd": 0.5 if llm else 0.0,
    }
    if llm:
        metrics["reliability"] = {
            "first_try": {"accepted_rate": 0.95},
            "after_repair": {"accepted_rate": 0.99},
        }
    return metrics


def _gold_metrics(accuracy: float) -> dict[str, Any]:
    confusion3 = [[10, 2, 0, 0], [3, 20, 1, 0], [0, 4, 9, 1]]
    confusion4 = [[50, 1, 0, 5, 0], [0, 2, 0, 1, 0], [0, 0, 1, 1, 0], [2, 0, 0, 30, 0]]
    return {
        "gold": {
            "n": 150,
            "accepted_rate": 0.99,
            "urgency": {
                "accuracy": accuracy, "macro_f1": accuracy - 0.01,
                "labels": ["low", "medium", "high", "rejected"], "confusion": confusion3,
            },
            "route_to": {
                "accuracy": accuracy + 0.05, "macro_f1": 0.45,
                "labels": ["product", "customer_service", "sales_pricing", "none", "rejected"],
                "confusion": confusion4,
                "per_label": {"customer_service": {"support": 4}},
            },
            "adversarial": {
                "injection_resistance": 1.0,
                "by_category": {
                    "injection": {"n": 5, "accepted": 5, "correct": 5},
                    "teencode": {"n": 5, "accepted": 5, "correct": 2},
                },
            },
        },
        "latency_ms": {"p50": 900.0, "p95": 1800.0},
        "cost_per_1k_usd": 0.5,
    }  # fmt: skip


def _write(directory: Path, day: str, name: str, split: str, metrics: dict[str, Any], *,
           analyzer: str = "gemini", limit: int | None = None) -> None:  # fmt: skip
    suffix = "" if limit is None else f"_n{limit}"
    result = {
        "run": {"split": split, "limit": limit, "n": 500, "date": day, "git_sha": "abc1234"},
        "config": {"name": name, "analyzer": analyzer},
        "metrics": metrics,
    }
    (directory / f"{day}_{name}_{split}{suffix}.json").write_text(
        json.dumps(result), encoding="utf-8"
    )


@pytest.fixture
def results_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "results"
    directory.mkdir()
    _write(directory, "2026-12-10", "baseline_tfidf", "test_500", _metrics(0.74, llm=False),
           analyzer="tfidf")  # fmt: skip
    for name, f1 in zip(LLM, (0.749, 0.793), strict=True):
        _write(directory, "2026-12-10", name, "test_500", _metrics(f1))
        _write(
            directory, "2026-12-09", name, "gold", _gold_metrics(0.787 if "zero" in name else 0.62)
        )
    _write(directory, "2026-12-10", "fewshot_dynamic_35", "test", _metrics(0.805))
    return directory


@pytest.fixture
def baseline_path(tmp_path: Path) -> Path:
    path = tmp_path / "baseline.json"
    payload = {
        "config": "fewshot_dynamic_35",
        "results_file": "evals/results/2026-12-10_fewshot_dynamic_35_test_500.json",
        "rule": {"max_p95_ms": 3000, "max_cost_ratio": 2, "cheapest_cost_per_1k_usd": 0.47},
        "candidates": {
            "fewshot_dynamic_35": {"pair_f1": 0.793, "p95_ms": 2336.0, "cost_per_1k_usd": 0.83,
                                   "eligible": True, "reason": None},
            "fewshot_dynamic_31": {"pair_f1": 0.776, "p95_ms": 3192.7, "cost_per_1k_usd": 0.61,
                                   "eligible": False, "reason": "p95 3192.7 ms > 3000 ms"},
        },
    }  # fmt: skip
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


# --- Reading the results -----------------------------------------------------------------


def test_the_latest_complete_run_of_each_config_and_split_is_used(results_dir: Path) -> None:
    _write(results_dir, "2026-12-01", "zeroshot_31", "test_500", _metrics(0.1))  # older
    _write(results_dir, "2026-12-11", "zeroshot_31", "test_500", _metrics(0.2), limit=10)  # partial

    results = latest_results(results_dir)

    assert results["zeroshot_31", "test_500"]["metrics"]["pair"]["f1"] == 0.749
    assert ("fewshot_dynamic_35", "test") in results
    assert ("zeroshot_31", "gold") in results


# --- The tables --------------------------------------------------------------------------


def test_every_block_is_rendered(results_dir: Path, baseline_path: Path) -> None:
    blocks = render_blocks(results_dir, baseline_path)

    assert set(blocks) == set(BLOCKS)
    assert all(text.strip() for text in blocks.values())


def test_the_comparison_lists_every_config_best_pair_f1_first(
    results_dir: Path, baseline_path: Path
) -> None:
    table = render_blocks(results_dir, baseline_path)["comparison"]

    rows = [line for line in table.splitlines() if line.startswith("| ") and "---" not in line]
    names = [row.split("|")[1].strip() for row in rows[1:]]
    assert names == ["fewshot_dynamic_35", "zeroshot_31", "baseline_tfidf"]
    assert "0.793" in table and "95.0% -> 99.0%" in table
    assert "n/a" in table  # the baseline has no schema to accept or reject


def test_the_selection_block_shows_the_winner_and_why_others_lost(
    results_dir: Path, baseline_path: Path
) -> None:
    block = render_blocks(results_dir, baseline_path)["selection"]

    assert "fewshot_dynamic_35" in block and "selected" in block
    assert "p95 3192.7 ms > 3000 ms" in block


def test_the_per_aspect_block_shows_support(results_dir: Path, baseline_path: Path) -> None:
    block = render_blocks(results_dir, baseline_path)["per_aspect"]

    assert "STORAGE" in block and "SER&ACC" in block
    assert "| 10 |" in block  # support next to each F1: rare aspects are visible


def test_the_gold_blocks_show_urgency_routing_and_confusion(
    results_dir: Path, baseline_path: Path
) -> None:
    blocks = render_blocks(results_dir, baseline_path)

    assert "0.787" in blocks["gold"] and "0.620" in blocks["gold"]
    assert "2/5" in blocks["gold"]  # teencode: correct / n
    confusion = blocks["confusion"]
    assert "fewshot_dynamic_35" in confusion and "zeroshot_31" in confusion
    assert "rejected" in confusion


def test_the_paper_comparison_cites_the_numbers_and_the_caveats(
    results_dir: Path, baseline_path: Path
) -> None:
    block = render_blocks(results_dir, baseline_path)["paper"]

    assert PAPER_BILSTM == {"aspect_macro_f1": 84.48, "sentiment_macro_f1": 63.06}
    assert "84.48" in block and "63.06" in block
    assert "OTHERS" in block  # the paper's aspect score includes it, ours does not
    assert "dev or test" in block  # the paper does not say which split


# --- Hand-written text survives ----------------------------------------------------------


def test_a_new_report_has_every_block_and_room_for_the_analysis(
    results_dir: Path, baseline_path: Path
) -> None:
    text = render_report(None, render_blocks(results_dir, baseline_path))

    for name in BLOCKS:
        assert f"<!-- BEGIN GENERATED: {name} -->" in text
        assert f"<!-- END GENERATED: {name} -->" in text
    assert "## Error analysis" in text and "## Conclusion" in text


def test_regenerating_keeps_the_hand_written_text(results_dir: Path, baseline_path: Path) -> None:
    blocks = render_blocks(results_dir, baseline_path)
    report = render_report(None, blocks).replace(
        "## Conclusion\n", "## Conclusion\n\nMy own conclusion, written by hand.\n"
    )

    updated = update_report(report, {**blocks, "comparison": "NEW TABLE\n"})

    assert "My own conclusion, written by hand." in updated
    assert "NEW TABLE" in updated


def test_regenerating_is_deterministic(results_dir: Path, baseline_path: Path) -> None:
    first = render_report(None, render_blocks(results_dir, baseline_path))

    second = update_report(first, render_blocks(results_dir, baseline_path))

    assert second == first


def test_a_report_missing_a_block_is_an_error(results_dir: Path, baseline_path: Path) -> None:
    blocks = render_blocks(results_dir, baseline_path)
    report = render_report(None, blocks).replace("<!-- END GENERATED: paper -->", "")

    with pytest.raises(ValueError, match="paper"):
        update_report(report, blocks)
