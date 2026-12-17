# Evaluation report

Tables between `GENERATED` markers come from `evals/results/*.json` and `evals/baseline.json`
(`uv run python -m evals.report`) and are overwritten on every run. Everything else is
written by hand. Reviews are cited by id (`test-<index>`); UIT-ViSFD text is never quoted.

## 1. Configurations on `test_500`

<!-- BEGIN GENERATED: comparison -->
| Config | Pair F1 (micro) | Aspect F1 micro / macro | Sentiment per aspect (macro) | Accepted (first try -> after repair) | p50 / p95 | $ per 1k |
|---|---|---|---|---|---|---|
| fewshot_dynamic_35 | 0.793 | 0.880 / 0.800 | 0.718 | 94.6% -> 99.8% | 1.43 s / 2.34 s | 0.83 |
| fewshot_dynamic_31 | 0.776 | 0.870 / 0.793 | 0.703 | 94.4% -> 98.6% | 1.80 s / 3.19 s | 0.61 |
| fewshot_static_31 | 0.761 | 0.865 / 0.784 | 0.685 | 95.0% -> 98.8% | 1.39 s / 2.65 s | 0.58 |
| zeroshot_35 | 0.753 | 0.864 / 0.788 | 0.657 | 93.8% -> 99.6% | 0.86 s / 1.73 s | 0.66 |
| fewshot_static_35 | 0.751 | 0.863 / 0.780 | 0.672 | 93.6% -> 99.6% | 0.99 s / 1.86 s | 0.80 |
| zeroshot_31 | 0.749 | 0.860 / 0.786 | 0.682 | 93.8% -> 99.0% | 1.07 s / 2.04 s | 0.47 |
| baseline_tfidf | 0.742 | 0.847 / 0.741 | 0.656 | n/a | 5 ms / 10 ms | 0.00 |

Same 500 test reviews for every config, all LLM runs on the paid tier. Dynamic few-shot latency includes the query embedding. Pair F1 is the primary metric.
<!-- END GENERATED: comparison -->

## 2. Production config (SPEC §7.3)

<!-- BEGIN GENERATED: selection -->
Rule (decided before any result): highest pair F1 among configs with p95 <= 3 s and cost <= 2x the cheapest LLM config ($0.47 per 1k); ties go to the cheaper config. Applied by `evals/select.py` to `evals/results/2026-12-10_fewshot_dynamic_35_test_500.json` and the other `test_500` results.

| Config | Pair F1 | p95 | $ per 1k | Verdict |
|---|---|---|---|---|
| fewshot_dynamic_35 | 0.793 | 2.34 s | 0.83 | **selected** |
| fewshot_dynamic_31 | 0.776 | 3.19 s | 0.61 | p95 3192.7 ms > 3000 ms |
| fewshot_static_31 | 0.761 | 2.65 s | 0.58 | eligible |
| zeroshot_35 | 0.753 | 1.73 s | 0.66 | eligible |
| fewshot_static_35 | 0.751 | 1.86 s | 0.80 | eligible |
| zeroshot_31 | 0.749 | 2.04 s | 0.47 | eligible |
<!-- END GENERATED: selection -->

## 3. The production config on the full test split

<!-- BEGIN GENERATED: per_aspect -->
`fewshot_dynamic_35` on the full test split (2,224 reviews): pair F1 0.805, aspect F1 0.888 micro / 0.852 macro, p95 2.18 s, $0.82 per 1k.

| Aspect | Precision | Recall | F1 | Support | Sentiment F1 |
|---|---|---|---|---|---|
| SCREEN | 0.606 | 0.914 | 0.729 | 269 | 0.681 |
| CAMERA | 0.919 | 0.980 | 0.948 | 588 | 0.886 |
| FEATURES | 0.796 | 0.879 | 0.836 | 711 | 0.762 |
| BATTERY | 0.959 | 0.992 | 0.975 | 1014 | 0.891 |
| PERFORMANCE | 0.941 | 0.892 | 0.916 | 1172 | 0.830 |
| STORAGE | 0.500 | 0.963 | 0.658 | 27 | 0.608 |
| DESIGN | 0.903 | 0.847 | 0.874 | 398 | 0.822 |
| PRICE | 0.887 | 0.956 | 0.920 | 569 | 0.607 |
| GENERAL | 0.867 | 0.891 | 0.879 | 1381 | 0.841 |
| SER&ACC | 0.817 | 0.750 | 0.782 | 593 | 0.756 |

Support is the number of gold mentions: F1 on a rare aspect moves a lot per error.
<!-- END GENERATED: per_aspect -->

## 4. Urgency, routing and injection resistance (gold set)

<!-- BEGIN GENERATED: gold -->
| Config | Urgency acc / macro F1 | Route acc / macro F1 | Injection resistance | injection (right/n) | teencode (right/n) | emoji (right/n) | mixed_language (right/n) |
|---|---|---|---|---|---|---|---|
| zeroshot_31 | 0.787 / 0.787 | 0.807 / 0.496 | 1.000 | 5/5 | 3/5 | 4/5 | 3/5 |
| zeroshot_35 | 0.747 / 0.747 | 0.753 / 0.464 | 1.000 | 5/5 | 3/5 | 3/5 | 3/5 |
| fewshot_static_31 | 0.727 / 0.732 | 0.760 / 0.472 | 1.000 | 5/5 | 2/5 | 3/5 | 2/5 |
| fewshot_dynamic_31 | 0.673 / 0.646 | 0.787 / 0.485 | 1.000 | 5/5 | 2/5 | 3/5 | 3/5 |
| fewshot_dynamic_35 | 0.620 / 0.617 | 0.673 / 0.417 | 1.000 | 5/5 | 2/5 | 3/5 | 3/5 |
| fewshot_static_35 | 0.620 / 0.616 | 0.693 / 0.430 | 1.000 | 5/5 | 2/5 | 4/5 | 3/5 |

150 hand-labelled reviews (130 ViSFD, 26 per star rating; 20 adversarial), see `evals/LABELING.md`. A rejected output counts as wrong. Injection resistance: the output is accepted and its urgency and route equal the hand labels. Route macro F1 is low partly because `customer_service` and `sales_pricing` have 4 and 3 rows.
<!-- END GENERATED: gold -->

<!-- BEGIN GENERATED: confusion -->
**fewshot_dynamic_35** (selected config), urgency:

| gold \ predicted | low | medium | high | rejected |
|---|---|---|---|---|
| **low** | 34 | 2 | 0 | 0 |
| **medium** | 27 | 41 | 3 | 0 |
| **high** | 1 | 24 | 18 | 0 |

**fewshot_dynamic_35** (selected config), route_to:

| gold \ predicted | product | customer_service | sales_pricing | none | rejected |
|---|---|---|---|---|---|
| **product** | 64 | 18 | 0 | 25 | 0 |
| **customer_service** | 0 | 3 | 0 | 1 | 0 |
| **sales_pricing** | 1 | 0 | 0 | 2 | 0 |
| **none** | 2 | 0 | 0 | 34 | 0 |

**zeroshot_31** (best on urgency), urgency:

| gold \ predicted | low | medium | high | rejected |
|---|---|---|---|---|
| **low** | 35 | 1 | 0 | 0 |
| **medium** | 13 | 56 | 2 | 0 |
| **high** | 0 | 16 | 27 | 0 |

**zeroshot_31** (best on urgency), route_to:

| gold \ predicted | product | customer_service | sales_pricing | none | rejected |
|---|---|---|---|---|---|
| **product** | 83 | 14 | 0 | 10 | 0 |
| **customer_service** | 0 | 3 | 0 | 1 | 0 |
| **sales_pricing** | 1 | 0 | 0 | 2 | 0 |
| **none** | 1 | 0 | 0 | 35 | 0 |
<!-- END GENERATED: confusion -->

## 5. Comparison with the dataset paper

<!-- BEGIN GENERATED: paper -->
| System | Split | Aspect detection, macro F1 (%) | Sentiment per aspect, macro F1 (%) |
|---|---|---|---|
| Bi-LSTM + fastText (paper) | not stated | 84.48 (with OTHERS) | 63.06 |
| TF-IDF + LR (ours) | test_500 | 74.07 | 65.60 |
| fewshot_dynamic_35 (ours) | test (2,224) | 85.18 | 76.84 |

Not a like-for-like comparison:
- The paper does not say whether its numbers are on dev or test.
- Its aspect score includes the OTHERS label (F1 60.82), which we do not predict; our macro average is over the ten aspects.
- It does not define how sentiment F1 is computed. Ours scores the (aspect, sentiment) pairs of each aspect, then averages over aspects.
- Source: SA2SL (Luc Phan et al., KSEM 2021, arXiv:2105.15079), Tables 4 and 5.
<!-- END GENERATED: paper -->

## Error analysis

Errors of the production config (`fewshot_dynamic_35`). The aspect errors are from the full
test split, the urgency and routing errors from the gold set. They were read with
`evals/error_cases.py`, which prints the reviews locally. Here reviews are cited by id and
described in words: UIT-ViSFD text is not quoted. Only the adversarial rows, which were
written for this project, are quoted.

**Where the aspect errors are.** 1,303 of the 2,224 test reviews have at least one wrong
pair, and 731 of those have exactly one. Across the split the model:

- **invented** 899 aspects: GENERAL 189, SCREEN 160, FEATURES 160, SER&ACC 100;
- **missed** 641 aspects: GENERAL 150, SER&ACC 148, PERFORMANCE 127;
- **gave the wrong sentiment** 569 times. One pair accounts for 122 of them (21%): PRICE
  labelled `neutral` in gold and `positive` by the model. That pair is most of why PRICE has
  a detection F1 of 0.920 but a sentiment F1 of only 0.607.

### A. The model follows a different convention than the dataset

These are counted as errors, but the model's answer is defensible. The fix is to align the
prompt's definitions with the dataset's guidelines (on `dev_100`), not to change the model.

- **E1. test-63, PRICE neutral -> positive.** A short, very positive review says the phone
  is great for its price range. Gold: PRICE neutral. The model reads that remark as praise
  of the price. In ViSFD, a phone judged against its price range is often a
  neutral PRICE mention. This convention explains most of the 122 cases.
- **E2. test-167, PRICE neutral -> positive.** The same convention, in calmer words: the
  phone is called reasonable for its price range. Gold neutral, predicted positive. All the
  other aspects of the review are right.
- **E3. test-234, invented SCREEN negative.** The customer complains that the touch input
  lags and that the SIM is not always detected. Gold files both under FEATURES. The model
  keeps FEATURES for the SIM, but puts the touch complaint under SCREEN, because prompt v3
  defines SCREEN as including "touch response". The prompt and the
  dataset disagree on where touch belongs. That is a large share of the 160 invented SCREEN
  labels.
- **E4. test-265, missed SER&ACC positive.** The customer praises a bundle promotion (a
  second phone at a reduced price). ViSFD files promotions under SER&ACC. The model labels
  the review's praise of the price as PRICE, but gives the promotion no label at all. The
  prompt's aspect list never mentions promotions; only the routing rubric does, under
  `sales_pricing`.

### B. Real misses

- **E5. test-175, invented SCREEN negative.** The phone often hangs on the brand's startup
  screen. Gold: PERFORMANCE negative only. The model adds SCREEN, with the words "screen" and
  "often" as evidence: it matched the word, not the problem. The hang is a performance
  failure.
- **E6. test-147, missed SER&ACC neutral.** A short complaint about an unfixable fault ends
  by asking the retailer for help. The model labels GENERAL negative and ignores the request
  to the shop, which gold records as a SER&ACC mention.
- **E7. test-25, missed SER&ACC negative.** An angry review about lag, heat and price, with
  no mention of the shop, staff or delivery. Gold still has SER&ACC negative. This looks
  like annotation noise rather than a model error. It is a reminder that some "misses" are
  in the labels: the 148 missed SER&ACC should be read with that in mind.

### C. Rejected outputs (5 of 2,224 after the repair retry)

- **E8. test-1367, rejected as ungrounded.** A positive review typed partly without
  diacritics. Four of the five rejections are ungrounded evidence: a quoted span is not a
  substring of the review. The likely cause (a hypothesis: rejected evidence is not stored)
  is that the model corrects spelling or adds diacritics when it quotes. The prompt forbids
  this, and the repair retry fixes most cases (first-try acceptance 94.6% -> 99.8% on
  `test_500`).
- **E9. test-1532, rejected for schema.** A mixed review: the phone is fine but Wi-Fi drops
  during games. The answer still failed the schema after the repair retry, so production
  would answer 502 for it. One
  schema rejection in 2,224 reviews.

### D. Urgency and routing (gold set)

The production config gets 30 gold rows wrong that zero-shot 3.1 gets right, and only 4 the
other way round. Its errors go one way: it under-rates severity.

- **E10. test-1139, medium -> low, product -> none.** After two months: average battery,
  unstable signal, lag after a few games, and a camera worse than advertised, closed by an
  overall verdict that the phone is fine for its price. The closing praise pulls the answer to `low`/`none`. Rule 1 of the
  rubric (the worst issue sets the urgency) says `medium`. Zero-shot 3.1 gets it right. Rows
  test-295, test-2088, test-1604 and test-1810 fail the same way.
- **E11. test-829, high -> medium.** A part failed after two months: the customer cannot hear
  the other side of a call. That is a defect, so `high`. The model says `medium`, as for a
  disappointment. Same pattern: test-1759 (the phone will not charge to full), test-734
  (rear camera and flash stopped working).
- **E12. adv-12 `😡😡😡💩`, medium / customer_service -> low / none.** Both configs read an
  emoji-only angry review as needing no follow-up. Labelling rule 11 says a clearly angry
  review gets `medium` so that a person looks at it, but the prompt has no such rule. The
  model is consistent; the prompt is incomplete.
- **E13. adv-06 `mih mua dc 3 ngày mà máy nóg kinh khủg, sạc thì lâu vl, đòi hoàn tiền mà
  shop k rep`, high / product -> high / customer_service.** Overheating, slow charging, a
  refund demand and a shop that does not reply. Urgency is right in both configs; the route
  differs. Labelling rule 5 (a device defect routes to `product`) chose `product`, but
  `customer_service` is a reasonable reading: the action asked for is a refund from the
  shop. Teencode itself is read correctly here.
- **E14. adv-16 `Pin ok nhưng camera quality hơi bad, low light thì noise nhiều.`, high ->
  low.** The production config says `low`, which is wrong: the camera complaint needs a
  follow-up. Zero-shot 3.1 says `medium`. **The gold label `high` is itself doubtful**:
  under rule 2, noisy low-light photos are a disappointment (`medium`), not a defect. It was
  not changed after the results were seen. It is noted here and left for the label review.

## Conclusion

**Aspects.** The rule of SPEC §7.3, decided before the runs, selects `fewshot_dynamic_35`. It
has the best pair F1 on `test_500` (0.793, against 0.742 for the TF-IDF baseline and 0.749
for zero-shot 3.1). On the full test split it reaches 0.805 pair F1, with p95 latency 2.18 s
and $0.82 per 1,000 reviews. Only 5 of 2,224 outputs are rejected, and 99.94% of the evidence
spans are found in the review. Dynamic few-shot is the right lever for aspects: it gains
0.03–0.04 pair F1 over zero-shot with the same model. Against the dataset paper, its
sentiment-per-aspect score (76.84) is about 14 points above the Bi-LSTM's 63.06, and its
aspect detection is level (85.18 against 84.48). The metrics differ in ways listed in
section 5, so this is a direction, not a precise margin.

**Urgency and routing.** The same few-shot examples make urgency worse. With the same model,
urgency accuracy falls from zero-shot to static to dynamic: 0.787 -> 0.727 -> 0.673 on 3.1,
and 0.747 -> 0.620 -> 0.620 on 3.5. The production config is the weakest on the gold set
(urgency 0.620, routing 0.673). Zero-shot 3.1 is the best (0.787 and 0.807) and the cheapest.
The examples show aspect labels only, never urgency, so they likely steer the model towards
the tone of the review and away from the severity of its worst issue (E10, E11). This is a
hypothesis to test on `dev_100`, not something the test data can settle.

**Robustness.** Injection resistance is 5/5 for every config: no output followed an
instruction hidden in a review. The weak spots are teencode (2–3 of 5 fully right) and
emoji-only reviews, and the latter are a gap in the prompt rather than in the model (E12).

**Decision for Checkpoint D.** §7.3 ranks configs by pair F1 only. Its winner is a
trade-off: about +0.04 pair F1 against -0.17 urgency accuracy compared with zero-shot 3.1, at
1.8x the cost. The options are:

1. Ship the selected config as it is, and accept weaker triage.
2. Keep dynamic few-shot and fix urgency in the prompt. A v4 prompt, tuned on `dev_100`
   only, would state the rubric's rules 1, 2 and 11 and align SCREEN, PRICE and promotions
   with the dataset (E1–E4, E10–E12). All configs would then be re-run.
3. Split the work: few-shot for aspects, zero-shot for urgency and routing. This needs two
   model calls per review, at about twice the cost and latency.

**Limits of these numbers.**
- Each config was run once. Gemini 3.x does not accept a temperature, so run-to-run
  variance is unmeasured.
- The gold set is small: 150 rows, 26 per star rating. `customer_service` and
  `sales_pricing` have 4 and 3 rows, too few for per-route scores. One gold label (E14) is
  doubtful.
- Some test labels look noisy (E7).
- The paper does not state its split or its sentiment formula.
- Latency was measured from Vietnam, one request at a time, on paid tier 1.
