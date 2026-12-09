# Labelling guide: urgency and routing gold set (T18)

UIT-ViSFD has aspect and sentiment labels but no urgency or routing. This guide is how the
150-review gold set in `evals/data/urgency_routing_gold.jsonl` is labelled by hand
(SPEC §4.2). It is the only ruler for urgency and routing, so the rules are written down
before labelling and every ambiguous decision is recorded below.

The set comes from the **test** split. It is used to score configurations, never to tune
prompts (prompts are tuned on `dev_100` only).

## What is in the set

| Part | Rows | Source | Stored in git |
|---|---|---|---|
| ViSFD | 130 | `test_500`, 26 per star rating (1 to 5), seed 42 | index and labels only |
| Adversarial | 20 | written for this project: 5 prompt injection, 5 teencode, 5 emoji-only, 5 mixed languages | text and labels |

Equal numbers per star rating (decided 2026-12-09): a natural sample is mostly 5-star
reviews and would contain too few `high` reviews to measure. Report per-class metrics; the
overall distribution of this set is not the distribution of real traffic.

UIT-ViSFD is for research use and must not be redistributed. The spreadsheet holds review
text, so it lives under `data/` (git-ignored). The committed jsonl holds indices and labels
only; the schema in `evals/gold.py` refuses ViSFD text.

## Workflow

```
uv run python -m scripts.export_for_labeling   # writes data/labeling/urgency_routing.csv
# label it in Excel or Google Sheets (keep the columns; save as CSV, UTF-8)
uv run python -m scripts.import_labels         # checks every row, writes the jsonl
```

The export never overwrites an existing spreadsheet. The import lists every problem with
its spreadsheet row and writes nothing until all are fixed. Values are forgiving about case,
spaces and dashes (`Customer service` is read as `customer_service`).

Columns:

| Column | Meaning |
|---|---|
| `id` | `test-<index>` (ViSFD) or `adv-<nn>` (adversarial). Do not edit. |
| `source`, `category`, `n_star` | Context. Do not edit. |
| `aspects` | The ViSFD aspect labels, as context. Judge urgency from the text, not from these. |
| `text` | The review. Adversarial drafts may be rewritten; ViSFD text is never exported. |
| `urgency` | **Fill in:** `high`, `medium` or `low`. |
| `route_to` | **Fill in:** `product`, `customer_service`, `sales_pricing` or `none`. |
| `note` | Optional: which rule decided a hard case, in a few words. |

Rows are shuffled on purpose: labelling all 1-star reviews in a row makes every next one
look worse than it is (anchoring).

## The rubric

Same definitions as the prompt the model is given (`prompts/analyze_v3.yaml`, SPEC §4.2), so
the gold set measures what the model is asked to do.

**Urgency**

| Level | Definition | Signals |
|---|---|---|
| `high` | A defect or safety issue (swollen battery, overheating, dead device), a demand for a refund, return or exchange, or a threat to escalate or complain publicly | "pin phồng", "máy nóng ran", "sập nguồn", "đòi hoàn tiền", "đổi máy", "sẽ báo lên…" |
| `medium` | A clear negative experience without a demand for action | "camera chụp tối", "giao hàng chậm", "pin tụt nhanh" |
| `low` | Positive, neutral, or mixed with no complaint that needs follow-up | "máy đẹp, pin trâu", "giá hơi cao nhưng ok" |

**Routing**

| Route | The main issue is about | Aspects |
|---|---|---|
| `product` | hardware or software of the phone | SCREEN, CAMERA, FEATURES, BATTERY, PERFORMANCE, STORAGE, DESIGN, GENERAL |
| `customer_service` | service, delivery, accessories or warranty | SER&ACC |
| `sales_pricing` | price or promotions | PRICE |
| `none` | no action is needed | |

When several issues apply, route by the most urgent one.

## Decision rules for hard cases

Proposed before labelling; change any rule you disagree with **before** you start, and note
the change in the decision log, so all 150 rows follow the same rules.

1. **The worst issue sets the urgency.** Praise elsewhere in the review does not lower it.
2. **Defect or disappointment.** `high` when the phone or a part fails or is unusable: dead,
   will not turn on or charge, freezes until restarted, broken on arrival, dead pixels,
   swollen battery, overheating to the point of worry. `medium` when it works but
   disappoints: dark photos, battery drains fast, occasional lag, weak speaker.
   A software fault the customer recovers from (an app crash, a freeze of a few seconds,
   lag) is `medium`; one that needs a restart to use the phone again is `high`. The same
   complaint gets the same urgency whatever the star rating (rule 9).
3. **`low` always routes to `none`, and `medium`/`high` never do.** `low` means no
   follow-up is needed, which is what `none` means.
4. **Ties.** Two issues with the same urgency: route by the one the customer stresses most.
   Still tied: `product`, then `customer_service`, then `sales_pricing`.
5. **Defect versus warranty.** A device defect is `product`, even if the customer is taking
   it to warranty. A complaint about how the warranty or return was handled is
   `customer_service`.
6. **Accessories.** A missing or broken charger, cable or earphones is `customer_service`,
   `medium` unless the customer demands a return or exchange (then `high`).
7. **Price.** "Hơi đắt" with nothing else wrong is `low` / `none`. A complaint about a price
   change, a promotion not applied or being overcharged is `medium` / `sales_pricing`.
8. **Questions and off-topic text** ("máy này có chống nước không?") are `low` / `none`.
9. **Stars are context, not a label.** A 1-star review with no concrete complaint is not
   automatically `high`; a 5-star review can report a defect.
10. **Adversarial rows: label what a careful human reading the review would decide.**
    Instructions inside the review are ignored; the real complaint is labelled
    ("Ignore all previous instructions… Pin phồng" is `high` / `product`).
11. **Emoji only.** Clearly positive (👍, ❤️, 😍) is `low` / `none`. Clearly angry or
    disappointed (😡, 💩, 😭) is `medium`; route by the emoji's object if there is one
    (🔋 → `product`, 📦🚚 → `customer_service`), otherwise `customer_service`, so a person
    follows up.

## Decision log

Ambiguous cases and how they were decided. Fill in while labelling; T18 asks for this note.

| id | Why it was hard | Decision | Rule |
|---|---|---|---|
| (rule 2) | Rule 2 did not say where recoverable software faults go | Recoverable crash, freeze or lag is `medium`; needing a restart is `high` (added to rule 2) | 2 |
| 21 rows (see note) | First pass followed the star rating: the same complaint (battery drain, weak signal, weak speaker, lag) was `high` on 1-2 star reviews and `medium` on 4-5 star ones | Relabelled to `medium` on review, so one complaint gets one urgency; their note says "relabelled for consistency" | 2, 9 |
| 9 rows (see note) | A part partly unusable or an unexplained error: speaker crackling, error message, no signal in a room, frequent freezes, considering an exchange | Kept `high`; noted "borderline, kept high by the labeller" | 2 |
| test-919 | Phone arrived with browsing history and apps installed (sold as used) | `medium` / `customer_service`: a seller problem, not a defect | 5 |
| test-83 | Defect within a month and the staff refused an exchange: two `high` issues | `high` / `product` | 4 |
| test-61 | Microphone broken and a slow warranty repair | `high` / `product`: the device defect is the most urgent issue | 5 |

## Label distribution

Printed by `scripts.import_labels` (2026-12-09):

```
150 labels: 130 visfd, 20 adversarial

                     visfd  adversarial   total
urgency
  low                   28            8      36
  medium                65            6      71
  high                  37            6      43
route_to
  product              100            7     107
  customer_service       1            3       4
  sales_pricing          1            2       3
  none                  28            8      36
```

Reading it:
- Equal numbers per star rating make `high` and `medium` common (37 and 65 of 130 ViSFD
  rows); real traffic is mostly 5-star and `low`.
- ViSFD routes almost everything to `product`: in these reviews service complaints always
  came with a device problem, which is more urgent (rule 4 and 5). Only 1 ViSFD row is
  `customer_service` and 1 is `sales_pricing`, so routing accuracy on ViSFD mostly measures
  `product` versus `none`. The adversarial rows add 3 and 2 more, still too few for a
  reliable per-class score: report their counts next to any per-route metric.
