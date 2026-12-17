# Romanized LID — selected Group 4 pipeline

The submitted notebook is retained as the readable source. The Stage 1 runner executes its benchmark logic headlessly: it verifies released assets, reconstructs the published models, reproduces the released ensemble, creates the seed-42 stratified 80/10/10 benchmark split, and fine-tunes the FastText and BERT components.

```bash
python stage1/run.py
```

The split must be 44,649/5,581/5,591 rows, including 409/51/52 Odia rows. FastText uses balanced training data, dimensions 8, character n-grams 3–6, word n-grams 4, 30 epochs, and validation selection across seeds 42/7/1 and the original learning-rate fallback ladder. BERT trains one epoch at LR `2e-5`, batch 32, max length 128, with only the final encoder layer, pooler, and classifier unfrozen. The ensemble threshold is selected on validation only and the held-out test is evaluated once.

Generated models, predictions, and `stage1_result.json` go under the ignored `stage1/work/` directory. The fresh validated compact record is copied to [`results/stage1.json`](results/stage1.json).

For Stage 3, place the supplied native train/test files under `stage3/data/` and the published model files under `stage3/models/`, then run:

```bash
cd stage3
python scripts/ftr_train.py
python scripts/bert_train.py --published_bert models/indiclid-bert.pt
python scripts/select_threshold.py
python scripts/test_eval.py
```
