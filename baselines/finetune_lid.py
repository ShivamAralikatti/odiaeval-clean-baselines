#!/usr/bin/env python3
"""Retrain IndicLID-FTR on the official romanized multilingual data."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import shutil
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import fasttext
import sklearn
from huggingface_hub import hf_hub_download
from sklearn.metrics import accuracy_score, classification_report, f1_score

from lid import CACHE, DATASET, DATASET_REVISION


ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "data" / "lid"
OUTPUT_ROOT = ROOT / "lid_finetuning"
TRAIN_URL = "https://github.com/AI4Bharat/IndicLID/releases/download/v1.0/roman_script_train_valid_data.zip"
TRAIN_SHA256 = "4ae7919f18cb34ab1b86b9b57ecbf9cccc86e587027802df11ae4ad21d041e6e"
TRAIN_MEMBER = "Roman_script_data/train_combine.txt"
VALIDATION_MEMBER = "Roman_script_data/valid_combine.txt"
TEST_FILE = "bhasha-abhijnaanam.zip"
ODIA_LABEL = "Oriya"
TEST_TO_TRAIN_LABEL = {"Manipuri": "Manipuri_Mei"}
RELEASED_MODEL_REVISION = "095728fe6963296961b48a2ede6d77950c8a0a3c"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def training_archive() -> Path:
    path = DATA_ROOT / "roman_script_train_valid_data.zip"
    if not path.exists() or sha256(path) != TRAIN_SHA256:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        with urlopen(TRAIN_URL) as source, temporary.open("wb") as destination:
            shutil.copyfileobj(source, destination)
        temporary.replace(path)
    assert sha256(path) == TRAIN_SHA256
    return path


def label(line: bytes) -> str:
    return line.split(maxsplit=1)[0].decode().removeprefix("__label__")


def counts(archive: zipfile.ZipFile, member: str) -> Counter:
    with archive.open(member) as source:
        return Counter(label(line) for line in source if line.strip())


def write_split(
    archive: zipfile.ZipFile,
    member: str,
    destination: Path,
    maximum_per_label: int | None,
    seed: int,
) -> Counter:
    source_counts = counts(archive, member)
    selected = {
        name: None if maximum_per_label is None or total <= maximum_per_label
        else set(random.Random(f"{seed}:{member}:{name}").sample(range(total), maximum_per_label))
        for name, total in source_counts.items()
    }
    seen = defaultdict(int)
    written = Counter()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with archive.open(member) as source, destination.open("wb") as output:
        for line in source:
            if not line.strip():
                continue
            name = label(line)
            index = seen[name]
            seen[name] += 1
            if selected[name] is None or index in selected[name]:
                output.write(line if line.endswith(b"\n") else line + b"\n")
                written[name] += 1
    expected = {name: min(total, maximum_per_label or total) for name, total in source_counts.items()}
    assert dict(written) == expected
    return written


def prepare(mode: str, smoke: bool) -> tuple[Path, Path, Counter, Counter]:
    data_dir = DATA_ROOT / (f"{mode}_smoke" if smoke else mode)
    train_path, validation_path = data_dir / "train.txt", data_dir / "validation.txt"
    train_limit = 100 if smoke else 100_000 if mode == "matched" else None
    validation_limit = 20 if smoke else 644 if mode == "matched" else None
    with zipfile.ZipFile(training_archive()) as archive:
        train_counts = write_split(archive, TRAIN_MEMBER, train_path, train_limit, 42)
        validation_counts = write_split(
            archive, VALIDATION_MEMBER, validation_path, validation_limit, 42
        )
    assert set(train_counts) == set(validation_counts) and len(train_counts) == 22
    return train_path, validation_path, train_counts, validation_counts


def test_rows() -> tuple[list[str], list[str]]:
    path = Path(hf_hub_download(
        DATASET, TEST_FILE, repo_type="dataset", revision=DATASET_REVISION, cache_dir=CACHE
    ))
    with zipfile.ZipFile(path) as archive:
        rows = json.loads(archive.read("bhasha-abhijnaanam.json"))["data"]
    rows = [row for row in rows if row["romanized sentence"].strip()]
    return (
        [row["romanized sentence"].replace("\n", " ") for row in rows],
        [row["language"] for row in rows],
    )


def normalized_text(line: bytes) -> str:
    parts = line.split(maxsplit=1)
    return b" ".join((parts[1] if len(parts) == 2 else b"").lower().split()).decode(errors="replace")


def overlap_counts(train_path: Path, validation_path: Path, test_texts: list[str]) -> dict:
    test = {" ".join(text.lower().split()) for text in test_texts}
    with validation_path.open("rb") as source:
        validation = {normalized_text(line) for line in source if line.strip()}
    with train_path.open("rb") as source:
        train_test = train_validation = 0
        for line in source:
            if not line.strip():
                continue
            text = normalized_text(line)
            train_test += text in test
            train_validation += text in validation
    return {
        "train_test_exact_text_matches": train_test,
        "train_validation_exact_text_matches": train_validation,
        "validation_test_exact_text_matches": len(validation & test),
    }


def run(args: argparse.Namespace) -> Path:
    train_path, validation_path, train_counts, validation_counts = prepare(args.mode, args.smoke)
    output_root = OUTPUT_ROOT / "released" / args.mode if args.recipe == "released" else OUTPUT_ROOT / args.mode
    run_root = output_root / ("smoke" if args.smoke else "checkpoints")
    result_path = output_root / ("smoke" if args.smoke else "results") / "lid.json"
    run_root.mkdir(parents=True, exist_ok=True)
    hyperparameters = {
        "loss": "hs", "dim": 8, "epoch": 1 if args.smoke else 84,
        "lr": 0.05, "ws": 5, "minCount": 1, "minn": 3, "maxn": 6,
        "neg": 5, "wordNgrams": 4, "bucket": 4_490_508,
        "lrUpdateRate": 100, "t": 0.0001, "thread": 12,
    } if args.recipe == "released" else {
        "loss": "hs", "dim": 8, "epoch": 1 if args.smoke else 5,
        "lr": 0.1, "thread": 1,
    }
    model = fasttext.train_supervised(input=str(train_path), verbose=2, **hyperparameters)
    model_path = run_root / "model.bin"
    model.save_model(str(model_path))

    texts, references = test_rows()
    references = [TEST_TO_TRAIN_LABEL.get(reference, reference) for reference in references]
    labels, _ = model.predict(texts)
    predictions = [prediction[0].removeprefix("__label__") for prediction in labels]
    classes = sorted(set(references))
    report = classification_report(
        references, predictions, labels=classes, output_dict=True, zero_division=0
    )
    result = {
        "status": "smoke_test" if args.smoke else "completed",
        "task": "romanized_language_identification",
        "run_type": f"{args.recipe}_hyperparameters_" + (
            "matched_per_language" if args.mode == "matched" else "full_multilingual_retraining"
        ),
        "model": {
            "name": "ai4bharat/IndicLID-FTR",
            "released_model_revision": RELEASED_MODEL_REVISION,
            "training_recipe": args.recipe,
            "implementation": "fastText supervised classifier",
            "saved_model": str(model_path.relative_to(ROOT.parent)),
        },
        "training_dataset": {
            "name": "AI4Bharat IndicLID Roman Script Training Data v1.0",
            "release_url": TRAIN_URL,
            "archive_sha256": TRAIN_SHA256,
            "machine_generated_romanized_data": True,
            "train_rows": sum(train_counts.values()),
            "validation_rows": sum(validation_counts.values()),
            "train_rows_by_label": dict(sorted(train_counts.items())),
            "validation_rows_by_label": dict(sorted(validation_counts.items())),
        },
        "held_out_test": {
            "name": DATASET,
            "revision": DATASET_REVISION,
            "file": TEST_FILE,
            "rows": len(references),
            "classes": len(classes),
        },
        "sampling": {"seed": 42, "equal_rows_per_language": args.mode == "matched"},
        "hyperparameters": hyperparameters,
        "metrics": {
            "accuracy": accuracy_score(references, predictions),
            "macro_f1": f1_score(references, predictions, labels=classes, average="macro", zero_division=0),
            "odia_f1": report[ODIA_LABEL]["f1-score"],
        },
        "leakage_check": overlap_counts(train_path, validation_path, texts),
        "comparison_note": "English-only and Odia-only LID training are undefined; this run learns all language labels and reports Odia F1 separately.",
        "environment": {
            "python": platform.python_version(), "fasttext": getattr(fasttext, "__version__", "unknown"),
            "scikit_learn": sklearn.__version__,
        },
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"result": str(result_path), **result["metrics"]}, indent=2))
    return result_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("full", "matched"), required=True)
    parser.add_argument("--recipe", choices=("released", "fixed"), default="released")
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
