# OdiaEval selected three-stage pipelines

This repository contains the strongest **complete and comparable** implementation selected for each OdiaEval objective after reviewing the original professor-run repository and the latest submissions from Groups 1–9.

Selection was based on the whole three-stage protocol, not the largest isolated number:

1. **Stage 1 — benchmark training:** fine-tune on the assigned benchmark and evaluate its locked test split.
2. **Stage 2 — native diagnosis:** apply the same frozen Stage 1 model to the locked Native Odia test set.
3. **Stage 3 — native training:** start again from the original pretrained model, train only on the Native Odia training pool using the Stage 1 recipe, then evaluate once on the unchanged Native Odia test set.

## Selected pipelines and results

| Objective | Selected source | Stage 1 | Stage 2 | Stage 3 |
|---|---|---:|---:|---:|
| Sentiment | Group 1 | **82.23% accuracy / 82.23 macro-F1** | **77.65% accuracy / 75.71 macro-F1** | **92.16% accuracy / 91.93 macro-F1** |
| NER | Group 2 | **40.89 entity-F1** | **8.80 entity-F1** | **2.83 entity-F1** |
| NLI | Group 3 | **76.91% accuracy / 76.95 macro-F1** | **87.12% accuracy / 87.10 macro-F1** | **34.47% accuracy / 20.92 macro-F1** |
| Romanized LID | Group 4 | **96.03% accuracy / 96.39 macro-F1 / 94.23 Odia F1** after fine-tuning; 80.46% reproduction | **52.91% Odia recall** | **94.25% accuracy / 58.85 macro-F1 / 97.02 Odia F1** |
| Hate speech | Group 6 | **90.02% accuracy / 90.02 macro-F1** | **89.17% accuracy / 51.22 macro-F1** | **99.03% accuracy / 49.76 macro-F1 / 0 hate-F1** |

The Stage 3 hate-speech accuracy is a majority-class failure: the model predicts `NON_HATE` for every test row. Macro-F1 and hate-class F1 are therefore the meaningful scores.

See [RESULTS.md](RESULTS.md) for row counts, gaps, caveats, and why each competing implementation was accepted or rejected. Exact source repositories and commits are recorded in [ATTRIBUTION.md](ATTRIBUTION.md), `selection_manifest.json`, and the machine-readable `results_summary.json`.

## Repository layout

Each objective directory contains only the code needed for its three stages and compact reference results:

- `sentiment/`
- `ner/`
- `nli/`
- `romanized_lid/`
- `hate_speech/`

Raw datasets, private annotations, model weights, caches, and API credentials are intentionally excluded. Put local data in each task's ignored `data/` directory and follow its README.

## Verification

```bash
python -m unittest discover -s tests -v
python -m py_compile sentiment/*.py sentiment/stage3/*.py \
  ner/stage2/*.py ner/stage3/*.py \
  nli/stage1/*.py nli/stage2/*.py nli/stage3/*.py \
  romanized_lid/stage3/scripts/*.py hate_speech/src/*.py
```

These checks validate the repository structure, selected commit identities, result contracts, JSON finiteness, and Python syntax. They do not repeat GPU training.
