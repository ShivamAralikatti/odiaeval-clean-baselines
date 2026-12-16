#!/usr/bin/env python3
"""Evaluate the public IndicLID-FTR checkpoint on romanized Bhasha-Abhijnaanam."""

from __future__ import annotations

import argparse
import json
import platform
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import fasttext
import sklearn
from huggingface_hub import hf_hub_download
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "data" / "hf"
MODEL_CACHE = ROOT.parent / ".cache" / "huggingface"
DATASET = "ai4bharat/Bhasha-Abhijnaanam"
DATASET_REVISION = "c54a95d9b9d62c891a03bd5da60715df7176b097"
MODEL = "ai4bharat/IndicLID-FTR"
MODEL_REVISION = "095728fe6963296961b48a2ede6d77950c8a0a3c"
LANGUAGE_CODES = {
    "Assamese": "asm_Latn", "Bangla": "ben_Latn", "Bodo": "brx_Latn",
    "Dogri": "doi_Latn", "Gujarati": "guj_Latn", "Hindi": "hin_Latn",
    "Kannada": "kan_Latn", "Kashmiri": "kas_Latn", "Konkani": "kok_Latn",
    "Maithili": "mai_Latn", "Malayalam": "mal_Latn", "Manipuri": "mni_Latn",
    "Marathi": "mar_Latn", "Nepali": "nep_Latn", "Oriya": "ori_Latn",
    "Punjabi": "pan_Latn", "Sanskrit": "san_Latn", "Santali": "sat_Latn",
    "Sindhi": "snd_Latn", "Tamil": "tam_Latn", "Telugu": "tel_Latn",
    "Urdu": "urd_Latn",
}


def run(output: Path) -> dict:
    dataset_path = Path(
        hf_hub_download(
            DATASET,
            "bhasha-abhijnaanam.zip",
            repo_type="dataset",
            revision=DATASET_REVISION,
            cache_dir=CACHE,
        )
    )
    model_path = hf_hub_download(
        MODEL,
        "model_baseline_roman.bin",
        revision=MODEL_REVISION,
        cache_dir=MODEL_CACHE,
    )
    with zipfile.ZipFile(dataset_path) as archive:
        all_rows = json.loads(archive.read("bhasha-abhijnaanam.json"))["data"]
    rows = [row for row in all_rows if row["romanized sentence"].strip()]
    references = [LANGUAGE_CODES[row["language"]] for row in rows]
    texts = [row["romanized sentence"].replace("\n", " ") for row in rows]
    labels, _ = fasttext.load_model(model_path).predict(texts)
    predictions = [label[0].removeprefix("__label__") for label in labels]
    classes = sorted(set(references))
    report = classification_report(
        references, predictions, labels=classes, output_dict=True, zero_division=0
    )
    accuracy = accuracy_score(references, predictions)
    result = {
        "task": "romanized_language_identification",
        "benchmark": {
            "dataset": DATASET,
            "revision": DATASET_REVISION,
            "romanized_test_rows": len(rows),
            "classes": len(classes),
        },
        "model": {"name": MODEL, "revision": MODEL_REVISION},
        "published_targets": {
            "ftr_accuracy": 0.71,
            "final_ensemble_accuracy": 0.804,
            "final_ensemble_odia_f1": 0.7644,
        },
        "metrics": {
            "accuracy": accuracy,
            "macro_precision": precision_score(references, predictions, average="macro", zero_division=0),
            "macro_recall": recall_score(references, predictions, average="macro", zero_division=0),
            "macro_f1": f1_score(references, predictions, average="macro", zero_division=0),
            "odia_f1": report["ori_Latn"]["f1-score"],
        },
        "target_met_within_2pp": bool(abs(accuracy - 0.71) <= 0.02),
        "note": "This safe runner reproduces the FTR component. The published 0.804 target uses the full legacy ensemble, whose BERT component is distributed as an unsafe Python pickle.",
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
        },
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    assert len(rows) == len(references) == len(predictions)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": str(output), **result["metrics"]}, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "lid.json")
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
