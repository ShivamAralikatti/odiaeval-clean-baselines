# Three-stage result record

## Sentiment — Group 1

| Stage | Train / validation / test | Result |
|---|---:|---:|
| 1: IndiSentiment140 | 1,216,925 / 152,116 / 152,116 | 82.23% accuracy; 82.23 macro-F1 |
| 2: frozen Stage 1 on native test | — / — / 255 | 77.65% accuracy; 75.71 macro-F1 |
| 3: Native Odia | 792 / 89 / 255 | 92.16% accuracy; 91.93 macro-F1 |

Selected because it is the strongest complete sentiment pipeline: exact de-duplication before splitting, two seeds, mean-softmax ensemble, locked native test, and Stage 1 settings retained in Stage 3. Group 8's Stage 3 result was 90.98% accuracy / 90.75 macro-F1, below Group 1.

## NER — Group 2

| Stage | Train / validation / test | Result |
|---|---:|---:|
| 1: Naamapadam | 196,793 / 993 / 994 | 40.89 entity-F1 |
| 2: frozen Stage 1 on native test | — / — / 450 | 8.80 entity-F1 |
| 3: Native Odia, Task 1 settings | 810 / 90 / 450 | 2.83 entity-F1 |

Selected over Group 5 because Group 2 provides a clearer split/evaluation implementation, reusable conversion code, bootstrap reporting, and explicit Task 1-setting rerun. Group 5 reported 39.83, 10.33, and 3.12 entity-F1; its slightly higher native scores do not outweigh its lower benchmark score and notebook-only pipeline. The original professor run reached 45.54 on Naamapadam but did not contain a complete comparable Stage 3 pipeline.

## NLI — Group 3

| Stage | Train / validation / test | Result |
|---|---:|---:|
| 1: IndicXNLI | 392,702 / 2,490 / 5,010 | 76.91% accuracy; 76.95 macro-F1 |
| 2: frozen Stage 1 on native test | — / — / 264 | 87.12% accuracy; 87.10 macro-F1 |
| 3: Native Odia, group-aware | 696 / 174 / 264 | 34.47% accuracy; 20.92 macro-F1 |

Selected because the current code and logs form a complete, aligned three-stage run. Group 9's six-epoch Stage 3 reached 76.52%, but its reported Stage 1/2 checkpoint stopped after about 1.5 epochs and its matching 1.5-epoch Stage 3 model artifacts were lost; mixing those scores would not be a like-for-like comparison.

## Romanized LID — Group 4

| Stage | Train / validation / test | Result |
|---|---:|---:|
| 1: Bhasha-Abhijnaanam split | 44,649 / 5,581 / 5,591 | Fine-tuned Track B: 96.03% accuracy; 96.39 macro-F1; 94.23 Odia F1. Released-ensemble reproduction: 80.46% / 67.42 / 72.26. |
| 2: frozen Stage 1 ensemble | — / — / 756 valid-Odia rows | 52.91% Odia recall |
| 3: Native Odia | 1,066 / 135 / 800 | 94.25% accuracy; 58.85 macro-F1; 97.02 Odia F1 |

Group 4 is the only submitted full Romanized-LID pipeline. Accuracy is misleading in Stage 3 because 756/800 rows are `valid_odia`; macro-F1 and reject recall (13.64%) must be reported with it. The two missing standalone Stage 3 training files were reconstructed directly from the submitted Task 1 notebook recipe and retained validation/test scripts.

## Hate speech — Group 6

| Stage | Train / validation / test | Result |
|---|---:|---:|
| 1: weak-labelled machine-translated Odia | 30,336 / 3,793 / 3,717 | 90.02% accuracy; 90.02 macro-F1; 90.03 hate-F1 |
| 2: frozen Stage 1 on native test | — / — / 1,034 | 89.17% accuracy; 51.22 macro-F1; 8.20 hate-F1 |
| 3: Native Odia | 1,365 / 171 / 1,034 after de-duplication | 99.03% accuracy; 49.76 macro-F1; 0 hate-F1 |

Selected over Group 7 because Group 6 has the stronger benchmark score, stronger primary native macro-F1, complete data-building/training/evaluation code, three Stage 3 seeds, and explicit leakage/gap analysis. All Stage 3 seeds collapsed to the majority class, so the 99.03% accuracy is not a successful hate detector.

## Important comparison rule

Results are not ranked by accuracy alone. A selected pipeline must preserve its Stage 1 model for Stage 2, start Stage 3 from fresh pretrained weights, select checkpoints using validation only, and evaluate the locked native test once. Scores from different languages, different test files, diagnostic test-selected thresholds, or unmatched schedules are recorded as context but not used as winners.
