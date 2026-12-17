# NER — selected Group 2 pipeline

Stage 1 is a cleaned standalone form of Group 2's selected recipe. It downloads the pinned Naamapadam Odia archive, verifies the official 196,793/993/994 row counts, applies first-subtoken BIO alignment, and fine-tunes IndicBERTv2-MLM-only.

```bash
python stage1/train.py
python stage2/evaluate_native.py --help
cd stage3
python convert_native.py --help
./run_task1_settings.sh
```

The Stage 1 recipe is seed 42, 10 epochs, LR `2e-5`, train/evaluation batches 32/64, max length 128, and best-validation entity-F1 checkpoint selection. The model and a machine-readable test result are written under the ignored `stage1/output/` directory.

Fresh validated record copied from that output: [`results/stage1.json`](results/stage1.json).

Stage 2 converts browser UTF-16 character spans to flat word-level BIO and evaluates the frozen Stage 1 model. Stage 3 uses the same converter and settings on native data. Use entity-level F1 as the headline metric; token accuracy is not comparable.
