# Sentiment — selected Group 1 pipeline

Stage 1 downloads IndiSentiment140, filters Odia-script rows, removes exact duplicates before splitting, creates one seed-42 stratified 80/10/10 split, trains seeds 42 and 43 with identical data, and averages their probabilities on the held-out test set.

```bash
python stage1_train.py
python stage2_evaluate_native.py --help
python stage3/train_native.py --help
```

Stage 1 uses IndicBERTv2-MLM-only, 5 epochs, LR `3e-5`, train/evaluation batches 32/64, max length 128, weight decay `0.01`, a 10% warmup, evaluation every 500 steps, and validation macro-F1 checkpoint selection. It writes a text report and machine-readable JSON under `results/`, plus separately saved seed checkpoints.

Fresh validated record: [`results/stage1.json`](results/stage1.json).

Stage 2 requires those frozen Stage 1 checkpoints and the locked native test file. Stage 3 starts from fresh IndicBERTv2 weights and uses only the native training pool.
