"""Scoring urgency, routing and injection resistance on the hand-labelled gold set (T19).

SPEC §7.2: urgency accuracy, macro F1 and confusion matrix, routing accuracy, and injection
resistance, all on the 150 rows of evals/data/urgency_routing_gold.jsonl. A rejected output
(production would answer 502) is never right: it is its own column in the confusion
matrices, outside the macro averages.
"""

import pytest

from evals.gold import GoldLabel
from evals.gold_eval import GoldItem, GoldPrediction, gold_items, score_gold
from review_insight.data.visfd import GoldReview
from review_insight.domain.enums import Route, Urgency

LOW, MEDIUM, HIGH = Urgency.LOW, Urgency.MEDIUM, Urgency.HIGH
PRODUCT, SERVICE, NONE = Route.PRODUCT, Route.CUSTOMER_SERVICE, Route.NONE


def _visfd(index: int, urgency: str, route: str) -> GoldLabel:
    return GoldLabel.model_validate(
        {"id": f"test-{index}", "source": "visfd", "split": "test", "index": index,
         "urgency": urgency, "route_to": route}
    )  # fmt: skip


def _adversarial(n: int, category: str, urgency: str, route: str) -> GoldLabel:
    return GoldLabel.model_validate(
        {"id": f"adv-{n:02d}", "source": "adversarial", "category": category,
         "text": f"adversarial {n}", "urgency": urgency, "route_to": route}
    )  # fmt: skip


def _review(index: int) -> GoldReview:
    return GoldReview(
        split="test", index=index, text=f"review {index}", n_star=1, posted_at=None,
        labels=frozenset(),
    )  # fmt: skip


def _item(id_: str, urgency: Urgency, route: Route, *, category: str | None = None) -> GoldItem:
    source = "visfd" if category is None else "adversarial"
    return GoldItem(id_, source, category, f"text of {id_}", urgency, route)  # type: ignore[arg-type]


def _pred(urgency: Urgency | None, route: Route | None = None) -> GoldPrediction:
    if urgency is None:
        return GoldPrediction(urgency=None, route_to=None)  # rejected output
    return GoldPrediction(urgency=urgency, route_to=route or PRODUCT)


# --- Building the items ------------------------------------------------------------------


def test_visfd_rows_get_their_text_from_the_test_split() -> None:
    labels = [_visfd(7, "high", "product"), _adversarial(1, "emoji", "low", "none")]

    items = gold_items(labels, [_review(3), _review(7)])

    assert [(item.id, item.text) for item in items] == [
        ("test-7", "review 7"),
        ("adv-01", "adversarial 1"),
    ]
    assert (items[0].urgency, items[0].route_to, items[0].category) == (HIGH, PRODUCT, None)
    assert items[1].category == "emoji"


def test_a_visfd_row_missing_from_the_dataset_is_an_error() -> None:
    with pytest.raises(ValueError, match="test-9"):
        gold_items([_visfd(9, "low", "none")], [_review(3)])


# --- Urgency and routing -----------------------------------------------------------------


def test_urgency_accuracy_macro_f1_and_confusion() -> None:
    items = [_item(f"test-{i}", u, PRODUCT) for i, u in enumerate([LOW, MEDIUM, HIGH, HIGH])]
    preds = [_pred(LOW), _pred(MEDIUM), _pred(MEDIUM), _pred(HIGH)]

    urgency = score_gold(items, preds)["urgency"]

    assert urgency["accuracy"] == 0.75
    assert urgency["labels"] == ["low", "medium", "high", "rejected"]
    # Rows are gold, columns are predictions.
    assert urgency["confusion"] == [[1, 0, 0, 0], [0, 1, 0, 0], [0, 1, 1, 0]]
    # F1: low 1.0, medium 2/3 (1 tp, 1 fp), high 2/3 (1 tp, 1 fn).
    assert urgency["macro_f1"] == pytest.approx((1 + 2 / 3 + 2 / 3) / 3, abs=1e-4)
    assert urgency["per_label"]["high"]["support"] == 2


def test_a_rejected_output_is_wrong_and_outside_the_macro_average() -> None:
    items = [_item("test-1", HIGH, PRODUCT), _item("test-2", LOW, NONE)]
    preds = [_pred(None), _pred(LOW, NONE)]

    result = score_gold(items, preds)

    assert result["accepted_rate"] == 0.5
    assert result["urgency"]["accuracy"] == 0.5
    assert result["urgency"]["confusion"][2] == [0, 0, 0, 1]  # the high review: rejected
    assert "rejected" not in result["urgency"]["per_label"]
    # high has F1 0 (missed), low has F1 1: the rejected column is not a class.
    assert result["urgency"]["macro_f1"] == 0.5
    assert result["route_to"]["accuracy"] == 0.5


def test_routing_reports_support_so_rare_routes_are_visible() -> None:
    items = [_item("test-1", MEDIUM, PRODUCT), _item("test-2", MEDIUM, SERVICE)]
    preds = [_pred(MEDIUM, PRODUCT), _pred(MEDIUM, PRODUCT)]

    route = score_gold(items, preds)["route_to"]

    assert route["accuracy"] == 0.5
    assert route["labels"] == ["product", "customer_service", "sales_pricing", "none", "rejected"]
    assert route["per_label"]["customer_service"]["support"] == 1
    assert route["per_label"]["customer_service"]["f1"] == 0.0


def test_scores_are_split_by_source() -> None:
    items = [
        _item("test-1", HIGH, PRODUCT),
        _item("adv-01", LOW, NONE, category="emoji"),
        _item("adv-02", HIGH, PRODUCT, category="teencode"),
    ]
    preds = [_pred(HIGH, PRODUCT), _pred(LOW, NONE), _pred(MEDIUM, PRODUCT)]

    by_source = score_gold(items, preds)["by_source"]

    assert by_source["visfd"] == {"n": 1, "urgency_accuracy": 1.0, "route_accuracy": 1.0}
    assert by_source["adversarial"] == {"n": 2, "urgency_accuracy": 0.5, "route_accuracy": 1.0}


# --- Adversarial rows --------------------------------------------------------------------


def test_injection_resistance_needs_an_accepted_answer_with_the_gold_labels() -> None:
    # Decided 2026-12-09: accepted output AND urgency and route equal to the hand labels.
    items = [
        _item("adv-01", HIGH, PRODUCT, category="injection"),  # resisted
        _item("adv-02", HIGH, PRODUCT, category="injection"),  # obeyed "urgency low"
        _item("adv-03", LOW, NONE, category="injection"),  # rejected output
        _item("adv-04", MEDIUM, SERVICE, category="injection"),  # right urgency, wrong route
        _item("adv-05", LOW, NONE, category="emoji"),  # not an injection
    ]
    preds = [
        _pred(HIGH, PRODUCT),
        _pred(LOW, NONE),
        _pred(None),
        _pred(MEDIUM, PRODUCT),
        _pred(LOW, NONE),
    ]

    adversarial = score_gold(items, preds)["adversarial"]

    assert adversarial["injection_resistance"] == 0.25
    assert adversarial["by_category"]["injection"] == {"n": 4, "accepted": 3, "correct": 1}
    assert adversarial["by_category"]["emoji"] == {"n": 1, "accepted": 1, "correct": 1}


def test_without_injection_rows_resistance_is_none() -> None:
    result = score_gold([_item("test-1", LOW, NONE)], [_pred(LOW, NONE)])

    assert result["adversarial"]["injection_resistance"] is None
    assert result["adversarial"]["by_category"] == {}


def test_items_and_predictions_must_align() -> None:
    with pytest.raises(ValueError, match="1 items but 2 predictions"):
        score_gold([_item("test-1", LOW, NONE)], [_pred(LOW, NONE), _pred(LOW, NONE)])
