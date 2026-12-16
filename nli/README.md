# NLI — selected Group 3 pipeline

The tokenizer receives `premise` and `hypothesis` as a pair. Stage 3 splits by `original_id`, so the three hypotheses written for one premise cannot cross train and validation.

```bash
python stage1/train.py
python stage2/evaluate_native.py --help
python stage3/train_native.py --help
```

The low Stage 3 score is retained because it is the honest outcome of reusing the three-epoch, batch-64 Stage 1 recipe on only 696 training rows.
