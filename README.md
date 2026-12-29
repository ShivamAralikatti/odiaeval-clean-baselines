# OdiaEval selected training pipelines

This repository is a clean execution package for the strongest complete implementation selected for each OdiaEval objective. Historical copied scores, model weights, caches, and private annotations are deliberately excluded. The committed Stage 1 records below were generated afresh from this repository.

The shared protocol is:

1. **Stage 1 — benchmark training:** fine-tune on the assigned benchmark and evaluate its held-out benchmark test split.
2. **Stage 2 — native diagnosis:** apply the frozen Stage 1 model to the locked Native Odia test set.
3. **Stage 3 — native training:** start again from the original pretrained model, train only on the Native Odia training pool with the Stage 1 recipe, and evaluate once on the unchanged Native Odia test set.

This cleanup starts a new result lineage: a metric is committed only after a fresh server run finishes and passes row-count, split, and finite-value checks.

## Selected code sources

Selection considers the full three-stage protocol, reproducibility, fixed test boundaries, and comparable settings—not the largest isolated score.

| Objective | Selected source | Source commit |
|---|---|---|
| Sentiment | [Group 1](https://github.com/AsmitaChhabra/odia-sentiment-indicbert) | `148feeebc5c84c6d466d48f42e78f2a03691ef96` |
| NER | [Group 2](https://github.com/chahat0311/odia-NER) | `c83cb308fe5048d814d6a14f1437548d1b4a964c` |
| NLI | [Group 3](https://github.com/poorvithdevang861/nlp-project) | `1214c465c7e88e3dd554712e7998beb390b2a7a5` |

No new ownership claim is made over adapted student code. The source repositories do not all declare the same software license, so this package should remain course/research material unless the respective authors approve broader redistribution.

## Stage 1 recipes

| Objective | Benchmark/model | Training and test settings |
|---|---|---|
| Sentiment | IndiSentiment140 / IndicBERTv2-MLM-only | Odia-script filter, pre-split exact deduplication, stratified 80/10/10 split with seed 42, seeds 42 and 43, 5 epochs, LR `3e-5`, batch 32, max length 128, probability ensemble on the shared test set |
| NER | Naamapadam Odia / IndicBERTv2-MLM-only | Official 196,793/993/994 splits, seed 42, 10 epochs, LR `2e-5`, batch 32, max length 128, first-subtoken BIO labels, entity-level F1 |
| NLI | IndicXNLI Odia / IndicBERTv2-MLM-only | Official 392,702/2,490/5,010 splits, 3 epochs, LR `2e-5`, batch 64, max length 256, paired premise/hypothesis input |

See each task README for commands and implementation details.

## Fresh Stage 1 rerun — 17 December 2026

The three retained tasks ran from cleanup commit `6f776d9a91b9973fa2c01403e466e636e8eb5ba6` on an NVIDIA RTX 6000 Ada server. The run used PyTorch `2.9.0+cu130`, Transformers `5.3.0`, and Datasets `4.8.4`; task-specific SeqEval, and Evaluate packages were layered without changing the recipes above.

| Objective | Train / validation / test | Fresh held-out result | Result file |
|---|---:|---|---|
| Sentiment | 1,216,925 / 152,116 / 152,116 | **80.83% accuracy / 80.83 macro-F1** (seeds 42+43 ensemble) | [`sentiment/results/stage1.json`](sentiment/results/stage1.json) |
| NER | 196,793 / 993 / 994 | **40.51 entity-F1** (43.88 precision / 37.62 recall) | [`ner/results/stage1.json`](ner/results/stage1.json) |
| NLI | 392,702 / 2,490 / 5,010 | **76.99% accuracy / 77.02 macro-F1** | [`nli/results/stage1.json`](nli/results/stage1.json) |

All three tasks reproduce their prescribed split sizes exactly.

## Repository layout

- `sentiment/` — benchmark training, frozen native evaluation, and native training.
- `ner/` — token alignment, entity-level evaluation, and native conversion/training.
- `nli/` — paired-input benchmark, native evaluation, and grouped native training.

Large generated outputs belong in ignored `output/`, `work/`, `artifacts/`, and checkpoint directories. Compact validated result records under each task's `results/` directory are force-added only after review.

## Verification

```bash
python -m unittest discover -s tests -v
python -m py_compile sentiment/*.py sentiment/stage3/*.py \
  ner/stage1/*.py ner/stage2/*.py ner/stage3/*.py \
  nli/stage1/*.py nli/stage2/*.py nli/stage3/*.py
```

These checks validate the repository structure, exact Stage 1 row contracts, finite result values, and Python syntax. They do not repeat GPU training.
