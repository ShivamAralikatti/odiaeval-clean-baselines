# Hate speech — selected Group 6 pipeline

Stages 1–2:

```bash
./run_all.sh
```

Stage 3 uses the Task 1 recipe and maps the three native annotation labels into the binary benchmark target:

- `hateful` → `HATE`
- `offensive`, `neither` → `NON_HATE`

```bash
cd src
NV3_SEED=42 python nv3_task1_recipe.py
NV3_SEED=43 python nv3_task1_recipe.py
NV3_SEED=44 python nv3_task1_recipe.py
```

Set `ODIAEVAL_ROOT` to a local work directory containing the expected raw/native input files. Reference outputs are under `results/`.
