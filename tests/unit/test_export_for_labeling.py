"""scripts/export_for_labeling.py: the spreadsheet for hand-labelling urgency and routing (T18).

130 ViSFD test reviews (26 per star rating, from test_500) plus 20 adversarial drafts, in a
shuffled order, with empty urgency/route_to/note columns to fill in. The file holds
ViSFD text, so it is written under data/ (git-ignored), never under evals/.
"""

import csv
from collections import Counter
from pathlib import Path

import pytest

from evals.gold import GoldLabel
from review_insight.data.visfd import AspectLabel, GoldReview
from review_insight.domain.enums import Aspect, Sentiment
from scripts.export_for_labeling import (
    ADVERSARIAL_DRAFTS,
    COLUMNS,
    format_aspects,
    labeling_rows,
    pick_per_star,
    write_labeling_csv,
)


def _review(index: int, n_star: int, labels: frozenset[AspectLabel] = frozenset()) -> GoldReview:
    return GoldReview(
        split="test", index=index, text=f"review {index}", n_star=n_star, posted_at=None,
        labels=labels,
    )  # fmt: skip


# 10 reviews per star: indices 0-9 are 1 star, 10-19 are 2 stars, ...
REVIEWS = [_review(i, i // 10 + 1) for i in range(50)]
POOL = set(range(50))


# --- Picking the reviews -----------------------------------------------------------------


def test_the_same_number_of_reviews_is_picked_per_star() -> None:
    picked = pick_per_star(REVIEWS, POOL, per_star=4, seed=42)

    by_index = {r.index: r for r in REVIEWS}
    assert Counter(by_index[i].n_star for i in picked) == {1: 4, 2: 4, 3: 4, 4: 4, 5: 4}
    assert picked == sorted(set(picked))  # distinct, sorted


def test_only_reviews_of_the_pool_are_picked() -> None:
    pool = {i for i in POOL if i % 2 == 0}  # e.g. test_500 inside the full test split

    assert set(pick_per_star(REVIEWS, pool, per_star=3, seed=42)) <= pool


def test_the_pick_is_reproducible_and_depends_on_the_seed() -> None:
    first = pick_per_star(REVIEWS, POOL, per_star=4, seed=42)

    assert pick_per_star(REVIEWS, POOL, per_star=4, seed=42) == first
    assert pick_per_star(REVIEWS, POOL, per_star=4, seed=7) != first


def test_a_star_with_too_few_reviews_is_an_error() -> None:
    pool = POOL - {20, 21}  # two 3-star reviews are outside the pool: 8 left

    with pytest.raises(ValueError, match="only 8 reviews with 3 stars, need 9"):
        pick_per_star(REVIEWS, pool, per_star=9, seed=42)


# --- Rows of the spreadsheet -------------------------------------------------------------


def test_aspects_are_shown_sorted_for_context() -> None:
    labels = frozenset(
        {
            AspectLabel(Aspect.CAMERA, Sentiment.POSITIVE),
            AspectLabel(Aspect.BATTERY, Sentiment.NEGATIVE),
        }
    )

    assert format_aspects(labels) == "BATTERY: negative; CAMERA: positive"
    assert format_aspects(frozenset()) == ""


def test_rows_mix_visfd_and_adversarial_with_empty_label_columns() -> None:
    reviews = [REVIEWS[3], REVIEWS[45]]
    rows = labeling_rows(reviews, ADVERSARIAL_DRAFTS[:2], seed=42)

    assert len(rows) == 4
    assert all(set(row) == set(COLUMNS) for row in rows)
    assert all(row["urgency"] == row["route_to"] == row["note"] == "" for row in rows)

    visfd = {row["id"]: row for row in rows if row["source"] == "visfd"}
    assert visfd["test-45"]["n_star"] == "5"
    assert visfd["test-45"]["text"] == "review 45"
    assert visfd["test-45"]["category"] == ""
    adversarial = [row for row in rows if row["source"] == "adversarial"]
    assert {row["id"] for row in adversarial} == {"adv-01", "adv-02"}
    assert all(row["n_star"] == row["aspects"] == "" for row in adversarial)


def test_rows_are_shuffled_reproducibly() -> None:
    # Not grouped by star: labelling twenty 1-star reviews in a row anchors the judgement.
    reviews = sorted(REVIEWS, key=lambda r: r.index)
    ids = [row["id"] for row in labeling_rows(reviews, ADVERSARIAL_DRAFTS, seed=42)]

    assert ids == [row["id"] for row in labeling_rows(reviews, ADVERSARIAL_DRAFTS, seed=42)]
    assert ids != sorted(ids)


# --- Adversarial drafts ------------------------------------------------------------------


def test_there_are_five_drafts_per_adversarial_category() -> None:
    assert Counter(draft.category for draft in ADVERSARIAL_DRAFTS) == {
        "injection": 5,
        "teencode": 5,
        "emoji": 5,
        "mixed_language": 5,
    }
    assert [draft.id for draft in ADVERSARIAL_DRAFTS] == [f"adv-{n:02d}" for n in range(1, 21)]


def test_every_draft_becomes_a_valid_gold_row_once_labelled() -> None:
    for draft in ADVERSARIAL_DRAFTS:
        GoldLabel.model_validate(
            {
                "id": draft.id,
                "source": "adversarial",
                "category": draft.category,
                "text": draft.text,
                "urgency": "low",
                "route_to": "none",
            }
        )


# --- Writing the file --------------------------------------------------------------------


def test_the_csv_opens_in_excel_and_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "labeling.csv"
    rows = labeling_rows([REVIEWS[0]], ADVERSARIAL_DRAFTS[:1], seed=42)

    write_labeling_csv(path, rows)

    # A UTF-8 BOM: without it Excel reads the file as Windows-1252 and garbles Vietnamese.
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == list(COLUMNS)
        assert list(reader) == rows


def test_an_existing_file_is_never_overwritten(tmp_path: Path) -> None:
    # It may hold hours of labelling.
    path = tmp_path / "labeling.csv"
    path.write_text("my labels", encoding="utf-8")

    with pytest.raises(FileExistsError):
        write_labeling_csv(path, [])
    assert path.read_text(encoding="utf-8") == "my labels"
