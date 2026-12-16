"""Run Group 4's Stage 1 notebook recipe without Colab-only cells."""

import argparse
import hashlib
import json
import os
import types
import urllib.request
import zipfile
from pathlib import Path

import fasttext
import fasttext.FastText as FT
import numpy as np
import torch
import transformers


HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE.parent / "stages_1_2" / "indiclid_pipeline.ipynb"
ASSETS = {
    "bhasha.zip": (
        "https://huggingface.co/datasets/ai4bharat/Bhasha-Abhijnaanam/resolve/main/"
        "bhasha-abhijnaanam.zip",
        "be4bd82c5b9b54528393bcbf4542a4f7f2ac9ee4fc1a3609f0ed685a1d252c19",
    ),
    "IndicLID-FTR.bin": (
        "https://huggingface.co/ai4bharat/IndicLID-FTR/resolve/main/model_baseline_roman.bin",
        "b691f6c44ad1ba04e18d1d8c649ecd3f7f091075600c9d78f3ce5d6c930fa7bf",
    ),
    "indiclid-bert.pt": (
        "https://huggingface.co/ai4bharat/IndicLID-BERT/resolve/main/basline_nn_simple.pt",
        "38462faf42b8b0a5ef66a548abffcf6b7e91f5f5576b54d39a6de96da4a4ce1c",
    ),
}
STAGE1_CELLS = (6, 8, 10, 12, 14, 16, 18, 20, 22, 24)


class _NumpyShim(types.ModuleType):
    def __getattr__(self, name):
        return getattr(np, name)

    @staticmethod
    def array(obj, *args, **kwargs):
        if kwargs.get("copy") is False:
            kwargs["copy"] = None
        return np.array(obj, *args, **kwargs)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_assets(work):
    for filename, (url, expected) in ASSETS.items():
        path = work / filename
        if not path.exists() or sha256(path) != expected:
            print(f"Downloading {filename}", flush=True)
            urllib.request.urlretrieve(url, path)
        actual = sha256(path)
        if actual != expected:
            raise RuntimeError(f"SHA-256 mismatch for {filename}: {actual}")
    dataset_file = work / "bhasha-abhijnaanam.json"
    if not dataset_file.exists():
        with zipfile.ZipFile(work / "bhasha.zip") as archive:
            archive.extractall(work)
    if not dataset_file.exists():
        raise RuntimeError("bhasha-abhijnaanam.json was not found after extraction")


def execute_notebook_stage1(work):
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    namespace = {
        "__name__": "__stage1_notebook__",
        "np": np,
        "fasttext": fasttext,
        "torch": torch,
        "transformers": transformers,
    }
    for index in STAGE1_CELLS:
        source = "".join(notebook["cells"][index]["source"])
        print(f"\n--- executing notebook cell {index} ---", flush=True)
        exec(compile(source, f"{NOTEBOOK.name}:cell-{index}", "exec"), namespace)
    return namespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=HERE / "work")
    args = parser.parse_args()
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        raise RuntimeError("Stage 1 requires a CUDA GPU")
    FT.np = _NumpyShim("numpy_shim")
    print(f"torch {torch.__version__} | transformers {transformers.__version__}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    download_assets(work)

    previous = Path.cwd()
    try:
        os.chdir(work)
        values = execute_notebook_stage1(work)
    finally:
        os.chdir(previous)

    splits = values["splits"]
    result = {
        "status": "completed",
        "task": "romanized_lid",
        "stage": 1,
        "dataset": "ai4bharat/Bhasha-Abhijnaanam",
        "models": ["ai4bharat/IndicLID-FTR", "ai4bharat/IndicLID-BERT"],
        "rows": {name: len(rows) for name, rows in splits.items()},
        "odia_rows": {
            name: sum(row["label"] == "ori" for row in rows)
            for name, rows in splits.items()
        },
        "settings": {
            "split_seed": values["SEED"],
            "bert_epochs": values["EPOCHS"],
            "bert_batch_size": values["BATCH"],
            "bert_learning_rate": values["LR"],
            "fasttext_seed": values["FTR_SEED"],
            "fasttext_learning_rate": values["FTR_LR"],
            "ensemble_threshold": values["B_THRESHOLD"],
        },
        "released_ftr": values["metrics_A_ftr"],
        "released_bert": values["metrics_A_bert"],
        "released_ensemble_at_0.6": values["metrics_A"],
        "released_ensemble_validation_threshold": values["metrics_A_val"],
        "finetuned_ftr": values["metrics_B1"],
        "finetuned_ensemble": values["metrics_B"],
    }
    result_path = work / "stage1_result.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"\nResult JSON saved to {result_path}")


if __name__ == "__main__":
    main()
