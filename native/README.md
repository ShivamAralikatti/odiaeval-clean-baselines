# Locked Native Odia evaluation

These are the shared server scripts used for the reported runs, formatted with portable paths. Use them rather than the separate student entry points to reproduce the main table. Stage 2 uses the frozen Stage 1 checkpoints. Stage 3 starts from the pretrained base, not those checkpoints. No new training is needed to read [the comparison](comparison.csv). Each task's results folder contains stage2.json and stage3.json (fractions, not percentages).

## Inputs and split

Use the private locked JSONL files matching [lock.json](lock.json), which lists row counts and SHA-256 hashes. Alternatively, from the repository root, recreate them with the original ordered December 29 audited binary-sentiment/NER/NLI train files and previous test files in separate directories. Use a fresh directory and compare the manifest before proceeding.

```bash
mkdir native-split
(cd native-split && python ../native/split.py /absolute/path/to/combined_train /absolute/path/to/old_test)
python -c 'import json; assert json.load(open("native-split/lock.json")) == json.load(open("native/lock.json"))'
```

Seed 42 retains 127 positive and 107 negative old test samples, all 450 old NER sentences plus 136 former training examples, and 85 old NLI premises with three hypotheses each. Exclude 21 old sentiment and 9 old NLI rows in quarantine. Never use the old NER training file with this test. This lock reuses earlier test examples; it is not an independent blind sample.

## Running from the repository root

Use the server environment (PyTorch 2.9.0 CUDA, Transformers 5.3.0, Accelerate, NumPy, scikit-learn, seqeval) with one BF16-capable GPU for training. For Stage 2, place saved Stage 1 checkpoints at the paths in [evaluate.py](evaluate.py), including both sentiment seeds. Stages write private predictions and local metrics in separate working directories. Use fresh directories, not existing experiment folders.

```bash
mkdir work-stage2 work-stage3
cp native/lock.json work-stage2/
cp native/lock.json work-stage3/
ln -s ../native-split/test work-stage2/test
ln -s ../native-split/train_pool work-stage3/train_pool
(cd work-stage2 && python ../native/evaluate.py)
(cd work-stage3 && CUDA_VISIBLE_DEVICES=0 python ../native/fit.py sentiment nli ner)
ln -s ../native-split/test work-stage3/test
(cd work-stage3 && python ../native/score.py && python ../native/verify.py)
```

Keep assertions enabled. Verification checks test order and gold agreement across stages, recomputes metrics and checks training IDs against the pool. The fit script reuses the repository NER conversion and Stage 1 label order. Both native evaluations use the same flat BIO conversion: 570 of 599 spans retained, 29 overlaps removed, 178 partial-word boundaries.

| Task | Train / validation / test | Stage 3 settings |
|---|---:|---|
| Sentiment | 816 / 91 / 234 | Seven of 914 filtered by script. Stratified validation. Seeds 42 and 43, average probabilities, 5 epochs, batch 32, LR 3e-5. |
| NER | 2,109 / 235 / 586 | Stratified by entity presence. 10 epochs, batch 32, LR 2e-5. Best validation F1 at epoch 7. |
| NLI | 813 / 204 / 255 | Split by premise, 271 / 68 / 85 premises. 3 epochs, batch 64, LR 2e-5. |

Sentiment and NLI used final weights because the 500-step evaluation interval exceeded both runs (130 and 39 steps). NLI never completed its 100-step warmup. No test-based tuning. The lock, aggregate metrics and code are published; annotations, row IDs, individual predictions and weights stay private.
