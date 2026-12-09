"""Convert the labelled spreadsheet into the committed gold set (SPEC §4.2, T18).

Usage (as a module, so `evals` is importable):
    uv run python -m scripts.import_labels

Reads data/labeling/urgency_routing.csv (from scripts/export_for_labeling.py, filled in by
hand) and writes evals/data/urgency_routing_gold.jsonl, then prints the label
distribution. Every problem is listed with its spreadsheet row, and nothing is written
while any remains. ViSFD rows keep their index and labels only: the review text stays in
the git-ignored spreadsheet.
"""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from evals.gold import (
    GOLD_PATH,
    LABELING_COLUMNS,
    LABELING_CSV,
    SAMPLES_PATH,
    GoldLabel,
    Source,
)
from review_insight.domain.enums import Route, Urgency

_VISFD_ID = re.compile(r"^test-(\d+)$")
_FIRST_DATA_ROW = 2  # row 1 of the spreadsheet is the header


def read_labeling_csv(path: Path) -> list[dict[str, str]]:
    """The rows as dicts. Accepts a BOM (Excel) or none (Google Sheets)."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in LABELING_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path.name}: missing columns: {', '.join(missing)}")
        return [{column: row.get(column) or "" for column in LABELING_COLUMNS} for row in reader]


def _label(value: str) -> str:
    """' Customer service ' -> 'customer_service': forgive case, spaces and dashes."""
    return value.strip().lower().replace("-", "_").replace(" ", "_")


def _explain(exc: ValidationError) -> str:
    """Pydantic errors as one line, with what was typed (the inputs are our own labels)."""
    parts = []
    for error in exc.errors():
        field = ".".join(str(part) for part in error["loc"])
        typed = error.get("input")
        got = f" (got {typed!r})" if field and isinstance(typed, str) else ""
        parts.append(f"{field + ': ' if field else ''}{error['msg']}{got}")
    return "; ".join(parts)


def _payload(row: dict[str, str]) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": row["id"].strip(),
        "source": row["source"].strip(),
        "urgency": _label(row["urgency"]),
        "route_to": _label(row["route_to"]),
        "note": row["note"].strip(),
    }
    if payload["source"] == "visfd":
        match = _VISFD_ID.match(payload["id"])
        if match is None:
            raise ValueError(f"id {payload['id']!r} is not test-<index>")
        # The text is deliberately not copied: UIT-ViSFD is not redistributed.
        payload |= {"split": "test", "index": int(match.group(1))}
    else:
        payload |= {"category": _label(row["category"]), "text": row["text"].strip()}
    return payload


def rows_to_gold(rows: Sequence[dict[str, str]]) -> tuple[list[GoldLabel], list[str]]:
    """Gold labels, or the list of problems (then no labels at all)."""
    labels: list[GoldLabel] = []
    errors: list[str] = []
    seen: set[str] = set()
    for row_no, row in enumerate(rows, start=_FIRST_DATA_ROW):
        where = f"row {row_no} ({row['id'].strip()})"
        if row["id"].strip() in seen:
            errors.append(f"{where}: duplicate id")
            continue
        seen.add(row["id"].strip())
        empty = [column for column in ("urgency", "route_to") if not row[column].strip()]
        if empty:
            errors.append(f"{where}: {' and '.join(empty)} is empty")
            continue
        try:
            labels.append(GoldLabel.model_validate(_payload(row)))
        except ValidationError as exc:
            errors.append(f"{where}: {_explain(exc)}")
        except ValueError as exc:
            errors.append(f"{where}: {exc}")
    return ([] if errors else labels), errors


def write_gold(path: Path, labels: Sequence[GoldLabel]) -> None:
    """One JSON object per line, LF endings, Vietnamese unescaped, unset fields left out."""
    lines = [
        json.dumps(label.model_dump(mode="json", exclude_none=True), ensure_ascii=False)
        for label in labels
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8", newline="\n")


def distribution(labels: Sequence[GoldLabel]) -> str:
    """Counts per urgency and per route, by source; zeros included."""
    sources: tuple[Source, ...] = ("visfd", "adversarial")
    by_source = Counter(label.source for label in labels)
    lines = [
        f"{len(labels)} labels: "
        + ", ".join(f"{by_source[source]} {source}" for source in sources),
        "",
        f"{'':<18}{'visfd':>8}{'adversarial':>13}{'total':>8}",
    ]
    for title, field, values in (
        ("urgency", "urgency", [u.value for u in Urgency]),
        ("route_to", "route_to", [r.value for r in Route]),
    ):
        lines.append(title)
        counts = Counter((label.source, getattr(label, field).value) for label in labels)
        for value in values:
            visfd, adversarial = counts["visfd", value], counts["adversarial", value]
            lines.append(f"  {value:<16}{visfd:>8}{adversarial:>13}{visfd + adversarial:>8}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--in", dest="source", type=Path, default=LABELING_CSV)
    parser.add_argument("--out", type=Path, default=GOLD_PATH)
    args = parser.parse_args()

    labels, errors = rows_to_gold(read_labeling_csv(args.source))
    # Gold rows must come from the evaluation sample, so every config is scored on them.
    samples = json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))["samples"]
    test_500 = set(samples["test_500"]["indices"])
    errors += [
        f"{label.id}: index {label.index} is not in test_500"
        for label in labels
        if label.source == "visfd" and label.index not in test_500
    ]
    if errors:
        print("\n".join(errors), file=sys.stderr)
        sys.exit(f"{len(errors)} problem(s); nothing written")

    write_gold(args.out, labels)
    print(distribution(labels))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
