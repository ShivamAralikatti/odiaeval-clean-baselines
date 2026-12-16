#!/usr/bin/env python3
"""Reproduce Group 1's full-size IndiSentiment140 Odia sentiment design.

Preparation is shared, while seeds 42 and 43 can be trained concurrently on
separate GPUs. The final command averages their softmax probabilities and also
evaluates the saved models on the common 998-row IndicSentiment test and the
private native-Odia test when supplied.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import platform
import re
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "true")

import datasets
import numpy as np
import pandas as pd
import sklearn
import torch
import transformers
from datasets import Dataset, DatasetDict, load_dataset, load_from_disk
from huggingface_hub import hf_hub_download
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)


ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = ROOT / "group1_matched_sentiment"
PREPARED = OUTPUT_ROOT / "prepared"
CHECKPOINTS = OUTPUT_ROOT / "checkpoints"
RESULTS = OUTPUT_ROOT / "results"
PREDICTIONS = OUTPUT_ROOT / "predictions"
CACHE = ROOT / "data" / "hf"

DATASET_NAME = "saurabh1003/IndiSentiment140"
DATASET_REVISION = "a7a8aec746ca98e2db0795e67fdb438616e2d1e6"
MODEL_NAME = "ai4bharat/IndicBERTv2-MLM-only"
MODEL_REVISION = "8598f13fe52443bc3fc054fcd665944560145b5c"
EXTERNAL_TEST_NAME = "ai4bharat/IndicSentiment"
EXTERNAL_TEST_REVISION = "dc8f3f66886531c6897fedffca1e938a68fc5013"
EXTERNAL_TEST_FILE = "data/test/or.json"

EXPECTED_COUNTS = {"filtered": 1_587_337, "duplicates_removed": 66_180,
                   "train": 1_216_925, "validation": 152_116, "test": 152_116}
SEEDS = (42, 43)
ODIA_PATTERN = re.compile(r"[\u0B00-\u0B7F]")


def is_odia_text(text: str | None, min_ratio: float = 0.3) -> bool:
    if not text:
        return False
    letters = [character for character in text if character.isalpha()]
    return bool(letters) and len(ODIA_PATTERN.findall(text)) / len(letters) > min_ratio


def clean_text(text: str) -> str:
    text = html.unescape(text)
    text = re.sub(r"\bamp\b", "&", text)
    text = re.sub(r"\bQuot\b", '"', text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()


def frame_digest(frame: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    for text, label in frame[["text", "label"]].itertuples(index=False, name=None):
        digest.update(str(label).encode())
        digest.update(b"\t")
        digest.update(text.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def prepare(num_proc: int) -> Path:
    if PREPARED.exists():
        raise FileExistsError(f"{PREPARED} already exists; remove it only if preparation must be redone")

    source = load_dataset(
        DATASET_NAME,
        revision=DATASET_REVISION,
    )["train"]
    odia = source.filter(lambda row: is_odia_text(row["text"]), num_proc=num_proc)
    frame = odia.to_pandas()[["text", "sentiment"]].rename(columns={"sentiment": "label"})
    frame["label"] = frame["label"].map({0: 0, 4: 1})
    frame = frame.dropna(subset=["text", "label"])
    frame["label"] = frame["label"].astype(int)
    before_dedup = len(frame)
    frame = frame.drop_duplicates(subset=["text"]).reset_index(drop=True)
    duplicates_removed = before_dedup - len(frame)
    frame["text"] = frame["text"].map(clean_text)
    frame = frame[frame["text"].str.len() > 0].reset_index(drop=True)

    train, temporary = train_test_split(
        frame, test_size=0.2, stratify=frame["label"], random_state=42
    )
    validation, test = train_test_split(
        temporary, test_size=0.5, stratify=temporary["label"], random_state=42
    )
    frames = {
        "train": train.reset_index(drop=True),
        "validation": validation.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }
    actual = {
        "filtered": len(odia),
        "duplicates_removed": duplicates_removed,
        **{name: len(value) for name, value in frames.items()},
    }
    if actual != EXPECTED_COUNTS:
        raise RuntimeError(f"Group 1 split mismatch: expected {EXPECTED_COUNTS}, got {actual}")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, revision=MODEL_REVISION, cache_dir=str(CACHE)
    )

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=128)

    encoded = DatasetDict()
    digests = {}
    label_counts = {}
    for name, split_frame in frames.items():
        digests[name] = frame_digest(split_frame)
        label_counts[name] = {
            str(label): int(count)
            for label, count in split_frame["label"].value_counts().sort_index().items()
        }
        split = Dataset.from_pandas(split_frame, preserve_index=False)
        encoded[name] = split.map(
            tokenize,
            batched=True,
            num_proc=num_proc,
            remove_columns=["text"],
            desc=f"Tokenizing {name}",
        )
    PREPARED.parent.mkdir(parents=True, exist_ok=True)
    encoded.save_to_disk(PREPARED)
    metadata = {
        "status": "prepared",
        "dataset": {"name": DATASET_NAME, "revision": DATASET_REVISION},
        "model_tokenizer": {"name": MODEL_NAME, "revision": MODEL_REVISION},
        "selection": "Odia Unicode characters / alphabetic characters > 0.3",
        "deduplication": "exact original text before cleaning and splitting",
        "cleaning": "HTML unescape, amp/Quot repair, whitespace collapse",
        "split": "stratified 80/10/10 with random_state=42",
        "counts": actual,
        "label_counts": label_counts,
        "split_sha256": digests,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (PREPARED / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(json.dumps(metadata, indent=2))
    return PREPARED


def metrics(prediction) -> dict[str, float]:
    predicted = np.argmax(prediction.predictions, axis=-1)
    return {
        "accuracy": accuracy_score(prediction.label_ids, predicted),
        "f1_macro": f1_score(prediction.label_ids, predicted, average="macro"),
    }


def train_seed(seed: int) -> Path:
    if seed not in SEEDS:
        raise ValueError(f"seed must be one of {SEEDS}")
    prepared = load_from_disk(PREPARED)
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, revision=MODEL_REVISION, cache_dir=str(CACHE)
    )
    set_seed(seed)
    run_root = CHECKPOINTS / f"seed_{seed}"
    best_model = run_root / "best_model"
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        revision=MODEL_REVISION,
        cache_dir=str(CACHE),
        num_labels=2,
        use_safetensors=False,
    )
    arguments = TrainingArguments(
        output_dir=str(run_root),
        learning_rate=3e-5,
        weight_decay=0.01,
        warmup_ratio=0.1,
        fp16=torch.cuda.is_available(),
        per_device_train_batch_size=32,
        per_device_eval_batch_size=64,
        num_train_epochs=5,
        eval_strategy="steps",
        eval_steps=500,
        save_strategy="steps",
        save_steps=500,
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        seed=seed,
        data_seed=seed,
        report_to=[],
        logging_steps=200,
        save_safetensors=False,
    )
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=prepared["train"],
        eval_dataset=prepared["validation"],
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=5)],
    )
    checkpoints = sorted(
        run_root.glob("checkpoint-*"), key=lambda path: int(path.name.rsplit("-", 1)[1])
    )
    train_result = trainer.train(resume_from_checkpoint=str(checkpoints[-1]) if checkpoints else None)
    validation = trainer.evaluate(prepared["validation"], metric_key_prefix="validation")
    prediction = trainer.predict(prepared["test"], metric_key_prefix="test")
    probabilities = torch.softmax(torch.from_numpy(prediction.predictions), dim=-1).numpy()
    test_metrics = metrics(prediction)
    trainer.save_model(best_model)
    tokenizer.save_pretrained(best_model)

    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        PREDICTIONS / f"seed_{seed}_test.npz",
        probabilities=probabilities,
        labels=prediction.label_ids,
    )
    result = {
        "status": "completed",
        "seed": seed,
        "train_rows": len(prepared["train"]),
        "validation_rows": len(prepared["validation"]),
        "test_rows": len(prepared["test"]),
        "model": {"name": MODEL_NAME, "revision": MODEL_REVISION},
        "metrics": {"train": train_result.metrics, "validation": validation, "test": test_metrics},
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "saved_model": str(best_model.relative_to(ROOT.parent)),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    result_path = RESULTS / f"seed_{seed}.json"
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2))
    return result_path


def read_jsonl_test(path: Path, text_key: str, label_key: str, label_map: dict) -> Dataset:
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get(label_key) in label_map:
            rows.append({"text": row[text_key], "label": label_map[row[label_key]]})
    return Dataset.from_list(rows)


def predict_saved_model(model_path: Path, raw: Dataset) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    encoded = raw.map(
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=128),
        batched=True,
        remove_columns=["text"],
    )
    model = AutoModelForSequenceClassification.from_pretrained(model_path, use_safetensors=False)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(model_path.parent / "inference_tmp"),
            per_device_eval_batch_size=64,
            report_to=[],
        ),
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
    )
    logits = trainer.predict(encoded).predictions
    probabilities = torch.softmax(torch.from_numpy(logits), dim=-1).numpy()
    del trainer, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return probabilities


def scored(probabilities: np.ndarray, labels: np.ndarray) -> dict:
    predicted = probabilities.argmax(axis=-1)
    return {
        "rows": int(len(labels)),
        "accuracy": float(accuracy_score(labels, predicted)),
        "macro_f1": float(f1_score(labels, predicted, average="macro")),
        "confusion_matrix": confusion_matrix(labels, predicted).tolist(),
    }


def aggregate(native_file: Path | None) -> Path:
    seed_arrays = [np.load(PREDICTIONS / f"seed_{seed}_test.npz") for seed in SEEDS]
    labels = seed_arrays[0]["labels"]
    if not all(np.array_equal(labels, item["labels"]) for item in seed_arrays[1:]):
        raise RuntimeError("seed predictions do not refer to the same held-out rows")
    ensemble = np.mean([item["probabilities"] for item in seed_arrays], axis=0)

    external_path = Path(hf_hub_download(
        EXTERNAL_TEST_NAME,
        EXTERNAL_TEST_FILE,
        repo_type="dataset",
        revision=EXTERNAL_TEST_REVISION,
        cache_dir=str(CACHE),
    ))
    external = read_jsonl_test(
        external_path, "INDIC REVIEW", "LABEL", {"Negative": 0, "Positive": 1}
    )
    evaluations = {"group1_held_out_test": scored(ensemble, labels)}
    datasets_to_evaluate = [("indic_sentiment_external_test", external)]
    if native_file:
        datasets_to_evaluate.append(
            ("native_odia_test", read_jsonl_test(native_file, "text", "label", {"negative": 0, "positive": 1}))
        )
    for name, raw in datasets_to_evaluate:
        probabilities = [
            predict_saved_model(CHECKPOINTS / f"seed_{seed}" / "best_model", raw)
            for seed in SEEDS
        ]
        evaluations[name] = scored(np.mean(probabilities, axis=0), np.asarray(raw["label"]))

    metadata = json.loads((PREPARED / "metadata.json").read_text())
    result = {
        "status": "completed",
        "experiment": "group_1_matched_full_size_odia_sentiment",
        "purpose": "direct comparison with Group 1 using the same pool, preprocessing, split, and seeds",
        "model": {"name": MODEL_NAME, "revision": MODEL_REVISION, "separately_fine_tuned_seeds": list(SEEDS)},
        "training_dataset": {
            "name": DATASET_NAME,
            "revision": DATASET_REVISION,
            **metadata["counts"],
            "split_sha256": metadata["split_sha256"],
        },
        "hyperparameters": {
            "epochs": 5,
            "learning_rate": 3e-5,
            "weight_decay": 0.01,
            "warmup_ratio": 0.1,
            "train_batch_size": 32,
            "eval_batch_size": 64,
            "max_length": 128,
            "seeds": list(SEEDS),
            "ensemble": "mean softmax probabilities",
            "checkpoint_selection": "validation macro-F1 every 500 steps",
        },
        "evaluations": evaluations,
        "comparability_note": (
            "Matches Group 1's intended settings; warmup_ratio=0.1 is used explicitly instead of "
            "their version-sensitive warmup_steps=0.1 spelling. Dataset and model revisions are pinned."
        ),
        "environment": {
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "python": platform.python_version(),
            "datasets": datasets.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    result_path = RESULTS / "sentiment.json"
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2))
    return result_path


def self_test() -> None:
    assert is_odia_text("ଏହା ଭଲ")
    assert not is_odia_text("this is English")
    assert clean_text("  ଭଲ   amp  Quot  ") == 'ଭଲ & "'
    frame = pd.DataFrame({"text": [f"sample {index}" for index in range(100)], "label": [0, 1] * 50})
    train, temporary = train_test_split(frame, test_size=0.2, stratify=frame["label"], random_state=42)
    validation, test = train_test_split(temporary, test_size=0.5, stratify=temporary["label"], random_state=42)
    assert tuple(map(len, (train, validation, test))) == (80, 10, 10)
    print("self-test passed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--prepare", action="store_true")
    actions.add_argument("--train-seed", type=int, choices=SEEDS)
    actions.add_argument("--aggregate", action="store_true")
    actions.add_argument("--self-test", action="store_true")
    parser.add_argument("--num-proc", type=int, default=10)
    parser.add_argument("--native-file", type=Path)
    args = parser.parse_args()
    if args.num_proc < 1:
        parser.error("--num-proc must be positive")
    if args.prepare:
        prepare(args.num_proc)
    elif args.train_seed is not None:
        train_seed(args.train_seed)
    elif args.aggregate:
        aggregate(args.native_file)
    else:
        self_test()


if __name__ == "__main__":
    main()
