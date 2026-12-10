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

_Written by hand: 10 or more annotated errors (id, gold, predicted, why), grouped by kind._

## Conclusion

_Written by hand._
