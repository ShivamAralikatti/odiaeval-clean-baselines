# Hate speech — selected Group 6 pipeline

Stage 1 first builds the reproducible weak-labelled Odia benchmark, then fine-tunes IndicBERTv2-MLM-only. Set `ODIAEVAL_ROOT` to a writable work directory; do not use `run_all.sh` when only Stage 1 is required because that script continues into native evaluation.

```bash
export ODIAEVAL_ROOT="$PWD/work"
python src/build_dataset.py
python src/finetune.py
```

Dataset construction uses the IndicAlign `Toxic_Matrix`, `HHRLHF_T`, and `Dolly_T` configurations. A pinned English RoBERTa teacher supplies weak binary labels; only high-confidence `HATE` and `NON_HATE` rows survive. Deduplication groups are kept intact in the seed-42 80/10/10 split and the classes are balanced.

Fine-tuning uses seed 42, 5 epochs, LR `2e-5`, train/evaluation batches 32/128, max length 256, weight decay `0.01`, 10% warmup, and validation macro-F1 checkpoint selection. Fresh metrics are written to `$ODIAEVAL_ROOT/artifacts/train_results.json`.

Fresh validated records: [`results/stage1.json`](results/stage1.json) and [`results/stage1_dataset_stats.json`](results/stage1_dataset_stats.json).

Stage 2 applies that frozen Stage 1 model to native data. Stage 3 starts again from the pretrained base and maps the three native annotation labels into the binary benchmark target:

- `hateful` → `HATE`
- `offensive`, `neither` → `NON_HATE`

```bash
cd src
NV3_SEED=42 python nv3_task1_recipe.py
NV3_SEED=43 python nv3_task1_recipe.py
NV3_SEED=44 python nv3_task1_recipe.py
```
