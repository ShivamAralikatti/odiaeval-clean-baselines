# Romanized LID — selected Group 4 pipeline

Stages 1–2 remain in the submitted notebook because it includes the released-model reconstruction, benchmark split, validation-only threshold selection, Task 1 fine-tuning, and frozen native evaluation.

For Stage 3, place the supplied native train/test files at `stage3/data/native_train.jsonl` and `stage3/data/native_test.jsonl`, and provide the published IndicLID model files under `stage3/models/`.

```bash
cd stage3
python scripts/ftr_train.py
python scripts/bert_train.py --published_bert models/indiclid-bert.pt
python scripts/select_threshold.py
python scripts/test_eval.py
```

The standalone `ftr_train.py` and `bert_train.py` are direct extractions of the submitted notebook's Task 1 recipe, applied to the native training split described in the Group 4 report.
