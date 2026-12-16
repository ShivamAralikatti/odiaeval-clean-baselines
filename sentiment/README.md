# Sentiment — selected Group 1 pipeline

Run from this directory. Stage 1 downloads and filters IndiSentiment140, removes exact duplicates before the 80/10/10 split, trains seeds 42 and 43, and ensembles probabilities. Stage 2 requires the two saved Stage 1 checkpoints and the locked 255-row native test file. Stage 3 starts from fresh IndicBERTv2 weights and uses the native training pool only.

```bash
python stage1_train.py
python stage2_evaluate_native.py --help
python stage3/train_native.py --help
```

Reference results are in `results/`. Raw data and checkpoints are ignored.
