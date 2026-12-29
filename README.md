# OdiaEval selected training pipelines

This repository contains the sentiment, NER and NLI pipelines and their results. The [labeled Native Odia train pool](native/data/train_pool/) and [locked test set](native/data/test/) are public. Use the training pool for training and validation only. The test labels are available for scoring, not model selection.

The shared protocol is:

1. **Stage 1 — benchmark training:** fine-tune on the assigned benchmark and evaluate its held-out benchmark test split.
2. **Stage 2 — native diagnosis:** apply the frozen Stage 1 model to the locked Native Odia test set.
3. **Stage 3 — native training:** start again from the original pretrained model, train only on the Native Odia training pool with the Stage 1 recipe, and evaluate once on the unchanged Native Odia test set.

This cleanup starts a new result lineage: a metric is committed only after a fresh server run finishes and passes row-count, split, and finite-value checks.

## Native Odia splits and dataset files

The train and validation counts below are the rows used in Stage 3. Each **Train pool** file contains both splits. Stages 2 and 3 use the same **Locked test** file.

| Task | Train | Validation | Locked test | Labeled JSONL files |
|---|---:|---:|---:|---|
| Binary sentiment | 816 | 91 | 234 | [Train pool](native/data/train_pool/01_sentiment_groups_1_8.jsonl) · [Locked test](native/data/test/01_sentiment_groups_1_8.jsonl) |
| NER | 2,109 | 235 | 586 | [Train pool](native/data/train_pool/02_ner_groups_2_5.jsonl) · [Locked test](native/data/test/02_ner_groups_2_5.jsonl) |
| NLI | 813 | 204 | 255 | [Train pool](native/data/train_pool/03_nli_groups_3_9_updated.jsonl) · [Locked test](native/data/test/03_nli_groups_3_9_updated.jsonl) |
| **Total** | **3,738** | **530** | **1,075** | |

Sentiment includes only positive and negative comments. The Odia-script filter excluded 7 of the 914 pool rows before splitting, leaving 907 for training and validation. NER counts sentences, not entities. NLI counts premise–hypothesis pairs; all three hypotheses for a premise stay together. See the [split instructions](native/README.md) and [file counts and hashes](native/data/lock.json).

## Results across all three stages

Only Stages 2 and 3 use the same test examples. Stage 1 uses each task's benchmark test. The change column shows percentage points calculated before rounding.

| Task | Metric | Stage 1: Benchmark | Stage 2: Native test | Stage 3: Native test | Stage 3 − Stage 2 |
|---|---|---:|---:|---:|---:|
| Sentiment | Accuracy | 80.83% | 77.35% | **91.03%** | +13.68 pp |
| Sentiment | Macro-F1 | 80.83% | 76.70% | **90.94%** | +14.23 pp |
| NER | Entity F1 | 40.51% | 8.75% | **44.44%** | +35.69 pp |
| NLI | Accuracy | 76.99% | **87.45%** | 33.73% | −53.73 pp |
| NLI | Macro-F1 | 77.02% | **87.41%** | 21.34% | −66.07 pp |

The native test contains 234 binary sentiment comments, 586 NER sentences and 255 NLI pairs. Stage 3 NLI predicted entailment 232 times and never predicted contradiction. Its 39 updates all fell within the 100-step warmup. This is the matched-settings result, not a tuned run.

[Run Stages 2 and 3](native/README.md) · [Comparison CSV](native/comparison.csv) · [Sentiment](sentiment/results/) · [NER](ner/results/) · [NLI](nli/results/)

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
