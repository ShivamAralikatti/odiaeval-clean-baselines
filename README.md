# OdiaEval clean reproducible baselines

This repository collects the strongest **verified and rerunnable** implementation for each OdiaEval task. Selection favors correct splits, pinned datasets/models, fixed held-out evaluation, and complete provenance over an isolated high score.

No raw dataset, native annotation, API key, or model checkpoint is committed. Public sources download automatically; trained weights and private evaluation files remain local.

## Selected implementations

| Task | Selected implementation | Training data | Held-out evaluation | Verified reference result |
|---|---|---|---|---:|
| Sentiment | Full-size two-seed IndicBERTv2 ensemble | IndiSentiment140, machine-translated Odia; 1,216,925 / 152,116 / 152,116 | Same fixed 152,116-row test split | **80.84% accuracy / 80.84 macro-F1** |
| Named Entity Recognition | Odia-supervised IndicBERTv2 token classifier | Naamapadam; 196,793 / 993 | Naamapadam 994-row test | **45.54 entity-F1** |
| Natural Language Inference | Odia-supervised IndicBERTv2 sequence classifier | IndicXNLI Odia; 392,702 / 2,490 | IndicXNLI 5,010-row test | **76.61% accuracy / 76.70 macro-F1** |
| Romanized Language ID | Official multilingual IndicLID fastText recipe | AI4Bharat Roman Script Training Data; 2,231,453 / 21,644 | Bhasha-Abhijnaanam 55,821 rows | **70.45% accuracy / 62.57 macro-F1 / 67.81 Odia F1** |
| Hate speech | Weakly supervised Odia IndicBERTv2 binary classifier | IndicAlign Odia with a pinned English teacher; 30,179 / 3,772 | 3,773 weak-label rows plus 179 independent Odia safety rows | **90.94 macro-F1 weak test; 60.21 macro-F1 independent test** |

The numbers above are reference outcomes from completed runs in the original `odiaEval` repository. Reruns can vary slightly across hardware and library builds. The JSON records under `reference_results/` preserve the exact completed-run metadata.

## Why these versions were selected

- **Sentiment:** matches Group 1's full data pool, preprocessing, 80/10/10 split, two seeds, and mean-softmax ensemble, while pinning revisions and making warmup unambiguous.
- **NER:** uses the correct Odia Naamapadam train/dev/test partitions and entity-level `seqeval` metrics. Higher results from Assamese sanity checks are not comparable.
- **NLI:** tokenizes premise and hypothesis as a pair, trains only on the Odia training split, selects on validation, and touches the fixed test once.
- **Romanized LID:** uses the official 22-language multilingual training data and released fastText settings. A single-language Odia classifier would not be a valid language identifier.
- **Hate speech:** retains complete teacher, threshold, balancing, dataset-revision, and independent-test provenance. Its primary classes are `NON_HATE` and `HATE`.

See [SELECTION_NOTES.md](SELECTION_NOTES.md) for the comparison rationale and important limitations.

## Setup

Python 3.11 and a CUDA GPU are recommended for transformer training. Romanized LID trains on CPU.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run the lightweight local verification before training:

```bash
python -m unittest discover -s tests -v
python baselines/finetune_sentiment_group1_matched.py --self-test
python baselines/finetune_hate_speech_odia.py --self-check
```

## Reproduce each task

### Sentiment

Preparation writes the exact pinned split. Seeds 42 and 43 may run on separate GPUs; aggregate only after both finish.

```bash
python baselines/finetune_sentiment_group1_matched.py --prepare
python baselines/finetune_sentiment_group1_matched.py --train-seed 42
python baselines/finetune_sentiment_group1_matched.py --train-seed 43
python baselines/finetune_sentiment_group1_matched.py --aggregate
```

Add `--native-file /absolute/path/to/native_sentiment.jsonl` only to the final command for a test-only native evaluation.

### Named Entity Recognition

```bash
python baselines/finetune.py --task ner --supervision-language odia
```

The seven BIO tags are `O`, `B-PER`, `I-PER`, `B-ORG`, `I-ORG`, `B-LOC`, and `I-LOC`.

### Natural Language Inference

```bash
python baselines/finetune.py --task xnli --supervision-language odia
```

Premise and hypothesis are passed separately to the tokenizer; the label is used only as the training target or evaluation reference.

### Romanized Language Identification

```bash
python baselines/finetune_lid.py --mode full --recipe released
```

This trains one 22-label model. The reported Odia F1 is the `Oriya` class score within that multilingual classifier.

### Hate speech

```bash
python baselines/finetune_hate_speech_odia.py
```

The teacher assigns only high-confidence binary weak labels. The independent Odia safety set is never used for training or checkpoint selection.

## Output locations

Generated datasets, caches, checkpoints, and predictions are ignored by Git. Result JSON files are written below `baselines/` in task-specific result directories. Keep the original JSON with every submitted score; it contains the exact revisions, row counts, seed, hyperparameters, and environment.

## Native Odia evaluation

Native annotations are test-only. Do not add them to training, validation, threshold selection, or checkpoint selection. The retained evaluator is:

```bash
python baselines/evaluate_native_annotations.py --help
```

Its explicit file arguments make accidental mixing harder. Hate-speech native labels are mapped for the binary model as `hateful -> HATE` and `offensive/neither -> NON_HATE`; preserve the original three-class annotation file separately.

## Provenance

The selected code was consolidated from the professor-run `ShivamAralikatti/odiaEval` experiments after comparison with the nine student repositories. Original authorship and dataset/model names remain documented; this repository is a cleaner execution package, not a claim that every component was newly authored here.
