"""evals/select.py: the production-config selection rule of SPEC §7.3, applied in code (T19).

"Choose the config with the highest pair F1 among those with p95 latency <= 3 s and cost
<= 2x the cheapest LLM config. Ties go to the cheaper config." Decided before any result
was seen; the code only applies it.
"""

import json
from pathlib import Path

import pytest

from evals.select import MATRIX, Candidate, baseline_payload, load_candidates, main, select


def _candidate(name: str, f1: float, p95: float, cost: float) -> Candidate:
    return Candidate(
        name=name, results_file=f"2026-12-10_{name}_test_500.json", pair_f1=f1,
        p95_ms=p95, cost_per_1k_usd=cost,
    )  # fmt: skip


def _write_result(
    directory: Path, name: str, *, day: str = "2026-12-10", f1: float = 0.8,
    p95: float = 2000.0, cost: float = 0.6, analyzer: str = "gemini", split: str = "test_500",
    limit: int | None = None,
) -> Path:  # fmt: skip
    suffix = "" if limit is None else f"_n{limit}"
    path = directory / f"{day}_{name}_{split}{suffix}.json"
    result = {
        "run": {"split": split, "limit": limit, "n": 500, "git_sha": "abc1234", "date": day},
        "config": {"name": name, "analyzer": analyzer},
        "metrics": {
            "pair": {"f1": f1},
            "latency_ms": {"p50": p95 / 2, "p95": p95},
            "cost_per_1k_usd": cost,
        },
    }
    path.write_text(json.dumps(result), encoding="utf-8")
    return path


# --- The rule ----------------------------------------------------------------------------


def test_the_highest_pair_f1_wins_among_eligible_configs() -> None:
    candidates = [
        _candidate("zeroshot_31", 0.78, 2000, 0.50),
        _candidate("fewshot_dynamic_31", 0.82, 2500, 0.62),
        _candidate("fewshot_dynamic_35", 0.83, 2100, 0.83),
    ]

    selection = select(candidates)

    assert selection.winner.name == "fewshot_dynamic_35"
    assert selection.cheapest_cost_per_1k_usd == 0.50


def test_a_p95_over_3_seconds_is_not_eligible() -> None:
    candidates = [
        _candidate("zeroshot_31", 0.78, 2000, 0.50),
        _candidate("fewshot_dynamic_35", 0.90, 3000.1, 0.60),  # just over 3 s
    ]

    selection = select(candidates)

    assert selection.winner.name == "zeroshot_31"
    assert selection.reasons["fewshot_dynamic_35"] == "p95 3000.1 ms > 3000 ms"


def test_exactly_3_seconds_is_eligible() -> None:
    selection = select([_candidate("a", 0.9, 3000.0, 0.5), _candidate("b", 0.8, 1000.0, 0.5)])

    assert selection.winner.name == "a"


def test_a_config_costing_over_twice_the_cheapest_is_not_eligible() -> None:
    candidates = [
        _candidate("zeroshot_31", 0.78, 2000, 0.40),
        _candidate("fewshot_dynamic_35", 0.90, 2000, 0.81),  # > 2 x 0.40
        _candidate("fewshot_static_35", 0.85, 2000, 0.80),  # exactly 2 x: eligible
    ]

    selection = select(candidates)

    assert selection.winner.name == "fewshot_static_35"
    assert selection.reasons["fewshot_dynamic_35"] == "cost $0.81/1k > 2 x $0.40/1k"


def test_the_cheapest_counts_every_llm_config_even_ineligible_ones() -> None:
    # The cost limit is 2 x the cheapest LLM config, whether or not that one is eligible.
    candidates = [
        _candidate("zeroshot_31", 0.70, 9000, 0.30),  # too slow, but sets the price floor
        _candidate("fewshot_dynamic_35", 0.90, 2000, 0.80),
        _candidate("fewshot_static_31", 0.75, 2000, 0.55),
    ]

    selection = select(candidates)

    assert selection.cheapest_cost_per_1k_usd == 0.30
    assert selection.winner.name == "fewshot_static_31"


def test_a_tie_on_pair_f1_goes_to_the_cheaper_config() -> None:
    candidates = [
        _candidate("fewshot_dynamic_35", 0.8301, 2000, 0.83),
        _candidate("fewshot_dynamic_31", 0.8301, 2000, 0.62),
    ]

    assert select(candidates).winner.name == "fewshot_dynamic_31"


def test_no_eligible_config_is_an_error() -> None:
    with pytest.raises(ValueError, match="no config meets"):
        select([_candidate("a", 0.9, 5000, 0.5), _candidate("b", 0.8, 4000, 0.5)])


# --- Loading the results -----------------------------------------------------------------


def test_the_matrix_is_the_six_llm_configs_of_spec_7_1() -> None:
    assert set(MATRIX) == {
        "zeroshot_31", "zeroshot_35", "fewshot_static_31", "fewshot_static_35",
        "fewshot_dynamic_31", "fewshot_dynamic_35",
    }  # fmt: skip


def test_candidates_are_read_from_the_test_500_results(tmp_path: Path) -> None:
    for name in MATRIX:
        _write_result(tmp_path, name)
    _write_result(tmp_path, "baseline_tfidf", analyzer="tfidf", p95=8.0, cost=0.0)
    _write_result(tmp_path, "zeroshot_31", split="dev_100", f1=0.99)  # another split
    _write_result(tmp_path, "zeroshot_31", limit=10, f1=0.99)  # a partial run

    candidates = load_candidates(tmp_path)

    assert sorted(c.name for c in candidates) == sorted(MATRIX)  # LLM configs only
    assert all(c.pair_f1 == 0.8 for c in candidates)


def test_the_latest_run_of_a_config_is_used(tmp_path: Path) -> None:
    for name in MATRIX:
        _write_result(tmp_path, name)
    _write_result(tmp_path, "zeroshot_31", day="2026-12-11", f1=0.81)

    by_name = {c.name: c for c in load_candidates(tmp_path)}

    assert by_name["zeroshot_31"].pair_f1 == 0.81
    assert by_name["zeroshot_31"].results_file == "2026-12-11_zeroshot_31_test_500.json"


def test_a_missing_config_stops_the_selection(tmp_path: Path) -> None:
    # Choosing among 5 of the 6 pre-registered configs would not be the pre-registered rule.
    for name in MATRIX[:-1]:
        _write_result(tmp_path, name)

    with pytest.raises(ValueError, match=f"no test_500 result for {MATRIX[-1]}"):
        load_candidates(tmp_path)


# --- baseline.json -----------------------------------------------------------------------


def test_the_baseline_records_the_winner_the_rule_and_every_candidate() -> None:
    candidates = [
        _candidate("zeroshot_31", 0.78, 2000, 0.50),
        _candidate("fewshot_dynamic_35", 0.83, 3500, 0.83),
    ]

    payload = baseline_payload(select(candidates), split="test_500")

    assert payload["config"] == "zeroshot_31"
    assert payload["config_file"] == "evals/configs/zeroshot_31.yaml"
    assert payload["results_file"] == "evals/results/2026-12-10_zeroshot_31_test_500.json"
    assert payload["metrics"] == {"pair_f1": 0.78, "p95_ms": 2000, "cost_per_1k_usd": 0.50}
    assert payload["rule"]["max_p95_ms"] == 3000
    assert payload["rule"]["max_cost_ratio"] == 2
    assert payload["candidates"]["fewshot_dynamic_35"] == {
        "pair_f1": 0.83,
        "p95_ms": 3500,
        "cost_per_1k_usd": 0.83,
        "eligible": False,
        "reason": "p95 3500 ms > 3000 ms",
    }
    assert payload["candidates"]["zeroshot_31"]["eligible"] is True


def test_main_writes_a_readable_baseline_file(tmp_path: Path) -> None:
    for name in MATRIX:
        _write_result(tmp_path, name)
    out = tmp_path / "baseline.json"

    assert main(["--results-dir", str(tmp_path), "--out", str(out)]) == 0

    content = out.read_text(encoding="utf-8")
    assert "SPEC §7.3" in content  # not "\u00a7": the file is read in pull requests
    assert content.endswith("}\n")
    assert json.loads(content)["config"] in MATRIX
