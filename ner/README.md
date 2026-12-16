# NER — selected Group 2 pipeline

Stage 1 is a cleaned standalone version of Group 2's selected efficient-pick recipe: the pinned Naamapadam archive, first-subtoken BIO alignment, 10 epochs, batch 32, learning rate `2e-5`, maximum length 128, and entity-level evaluation. Stage 2 converts browser UTF-16 character spans to flat word-level BIO and evaluates the frozen model. Stage 3 uses the same converter and settings on native data.

```bash
python stage1/train.py
python stage2/evaluate_native.py --help
cd stage3
python convert_native.py --help
./run_task1_settings.sh
```

Use entity-level F1 as the headline metric; token accuracy is not comparable.
