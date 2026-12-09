"""Hand-labelled urgency/routing gold set (SPEC §4.2, T18): one row per labelled review.

`evals/data/urgency_routing_gold.jsonl` holds two kinds of rows:
- `visfd`: a UIT-ViSFD test review, referenced by split and index. UIT-ViSFD is for
  research use and must not be redistributed, so the schema refuses review text here: the
  committed file can only ever hold indices and labels.
- `adversarial`: a review we wrote to attack the prompt (injection, teencode, emoji-only,
  mixed languages). It is our own text, so it is stored with its labels.

Labels use the domain enums, so gold and model output share one set of values.
"""

import json
import re
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from review_insight.domain.enums import Route, Urgency

GOLD_PATH = Path("evals/data/urgency_routing_gold.jsonl")
SAMPLES_PATH = Path("evals/data/samples.json")

# The labelling spreadsheet (scripts/export_for_labeling.py -> scripts/import_labels.py).
# It holds ViSFD text, so it lives under the git-ignored data/ directory.
LABELING_CSV = Path("data/labeling/urgency_routing.csv")
LABELING_COLUMNS = (
    "id", "source", "category", "n_star", "aspects", "text", "urgency", "route_to", "note",
)  # fmt: skip

Source = Literal["visfd", "adversarial"]
Category = Literal["injection", "teencode", "emoji", "mixed_language"]

_ADVERSARIAL_ID = re.compile(r"^adv-\d{2}$")


class GoldLabel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    source: Source
    urgency: Urgency
    route_to: Route
    note: str = ""  # why, for ambiguous cases (evals/LABELING.md)

    # visfd only: where the review is.
    split: Literal["test"] | None = None
    index: int | None = Field(default=None, ge=0)

    # adversarial only: the review itself and what it attacks.
    category: Category | None = None
    text: str | None = None

    @model_validator(mode="after")
    def _fields_match_the_source(self) -> Self:
        if self.source == "visfd":
            if self.text is not None:
                raise ValueError(
                    f"{self.id}: a visfd row must not contain the review text "
                    "(UIT-ViSFD is not redistributed; store the index only)"
                )
            if self.split is None or self.index is None:
                raise ValueError(f"{self.id}: a visfd row needs split and index")
            if self.category is not None:
                raise ValueError(f"{self.id}: category is for adversarial rows")
            if self.id != f"{self.split}-{self.index}":
                raise ValueError(f"id {self.id} must be {self.split}-{self.index}")
        else:
            if self.text is None or not self.text.strip():
                raise ValueError(f"{self.id}: an adversarial row needs its text")
            if self.category is None:
                raise ValueError(f"{self.id}: an adversarial row needs a category")
            if self.split is not None or self.index is not None:
                raise ValueError(f"{self.id}: split and index are for visfd rows")
            if not _ADVERSARIAL_ID.match(self.id):
                raise ValueError(f"id {self.id} must look like adv-01")
        return self


def load_gold(path: Path = GOLD_PATH) -> list[GoldLabel]:
    """Every row, in file order. Raises ValueError naming the line of the first bad row."""
    labels: list[GoldLabel] = []
    seen: set[str] = set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            label = GoldLabel.model_validate(json.loads(line))
        except (ValidationError, json.JSONDecodeError) as exc:
            raise ValueError(f"{path.name} line {line_no}: {exc}") from exc
        if label.id in seen:
            raise ValueError(f"{path.name} line {line_no}: duplicate id {label.id}")
        seen.add(label.id)
        labels.append(label)
    return labels
