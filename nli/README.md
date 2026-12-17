# NLI — selected Group 3 pipeline

The tokenizer receives `premise` and `hypothesis` as a pair. Stage 1 uses the official Odia IndicXNLI train, validation, and test files with IndicBERTv2-MLM-only.

```bash
python stage1/train.py
python stage2/evaluate_native.py --help
python stage3/train_native.py --help
```

The Stage 1 recipe is 3 epochs, LR `2e-5`, train/evaluation batch 64, max length 256, weight decay `0.01`, 100 warmup steps, and validation macro-F1 checkpoint selection. The model stays under the ignored Stage 1 output directory and a compact test record is written to `results/stage1.json`.

Fresh validated record: [`results/stage1.json`](results/stage1.json).

Stage 3 splits by `original_id`, so the three hypotheses written for one premise cannot cross train and validation.
