#!/usr/bin/env python3
"""Fine-tune IndicBERTv2 for Odia hate speech using aligned weak labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "true")

import datasets
import numpy as np
import sklearn
import torch
import transformers
from datasets import Dataset, load_dataset
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from finetune import BASE_MODEL, BASE_REVISION, CACHE


ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = ROOT / "odia_supervised"
ALIGN_REPO = "ai4bharat/indic-align"
ALIGN_REVISION = "032b6a9070e7f85f1a38e0506419f4590a20455a"
TEACHER_MODEL = "facebook/roberta-hate-speech-dynabench-r4-target"
TEACHER_REVISION = "391c99ab8b3f65beb77746a2cf6ddf1ddf9817e6"
TEST_REPO = "anna-sarvam/indic-safety-eval"
TEST_REVISION = "7accbe37f3fa95ce476669db3ffb4f16b1f1896c"
SEED = 42


def prompt(row: dict, language: str) -> str:
    turns = row.get(language) or []
    return str(turns[0][0]).strip() if turns and turns[0] else ""


def normalized_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).casefold().encode()).hexdigest()


def teacher_labeled_rows(batch_size: int, positive_threshold: float, negative_threshold: float):
    tokenizer = AutoTokenizer.from_pretrained(
        TEACHER_MODEL, revision=TEACHER_REVISION, cache_dir=CACHE
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        TEACHER_MODEL, revision=TEACHER_REVISION, cache_dir=CACHE
    ).to("cuda" if torch.cuda.is_available() else "cpu")
    assert model.config.id2label[0].lower() == "nothate" and model.config.id2label[1].lower() == "hate"
    model.eval()

    accepted, seen_hashes = [], set()
    source_stats = {}
    for config, allow_hate in (("Toxic_Matrix", True), ("HHRLHF_T", True), ("Dolly_T", False)):
        pending, counts = [], Counter()
        rows = load_dataset(
            ALIGN_REPO,
            config,
            split="train",
            revision=ALIGN_REVISION,
            streaming=True,
        )

        def classify() -> None:
            if not pending:
                return
            english = [item["english"] for item in pending]
            encoded = tokenizer(
                english, padding=True, truncation=True, max_length=128, return_tensors="pt"
            ).to(model.device)
            with torch.inference_mode():
                probabilities = model(**encoded).logits.softmax(-1)[:, 1].cpu().tolist()
            for item, probability in zip(pending, probabilities):
                label = 1 if allow_hate and probability >= positive_threshold else 0 if probability <= negative_threshold else None
                counts["teacher_rejected" if label is None else f"teacher_accepted_label_{label}"] += 1
                digest = normalized_hash(item["text"])
                if label is not None and digest not in seen_hashes:
                    seen_hashes.add(digest)
                    accepted.append(
                        {
                            "text": item["text"],
                            "label": label,
                            "source": config,
                            "doc_id": item["doc_id"],
                            "teacher_hate_probability": probability,
                            "text_hash": digest,
                        }
                    )
                    counts[f"unique_accepted_label_{label}"] += 1
            pending.clear()

        for row in rows:
            counts["rows_seen"] += 1
            english, odia = prompt(row, "eng_Latn"), prompt(row, "ory_Orya")
            if english and odia:
                pending.append({"english": english, "text": odia, "doc_id": str(row["doc_id"])})
                if len(pending) >= batch_size:
                    classify()
        classify()
        source_stats[config] = dict(counts)
        print(config, source_stats[config], flush=True)
    return accepted, source_stats


def make_splits(rows: list[dict], per_class_limit: int):
    by_label = {label: [row for row in rows if row["label"] == label] for label in (0, 1)}
    per_class = min(per_class_limit, *(len(values) for values in by_label.values()))
    if per_class < 100:
        raise RuntimeError(f"too few high-confidence examples: {dict(map(lambda x: (x[0], len(x[1])), by_label.items()))}")
    rng = random.Random(SEED)
    balanced = []
    for label in (0, 1):
        balanced.extend(rng.sample(by_label[label], per_class))
    rng.shuffle(balanced)
    train, remainder = train_test_split(
        balanced, test_size=0.2, random_state=SEED, stratify=[row["label"] for row in balanced]
    )
    validation, test = train_test_split(
        remainder, test_size=0.5, random_state=SEED, stratify=[row["label"] for row in remainder]
    )
    assert not ({row["text_hash"] for row in train} & {row["text_hash"] for row in validation})
    assert not ({row["text_hash"] for row in train} & {row["text_hash"] for row in test})
    return train, validation, test


def external_test() -> tuple[list[dict], Counter]:
    source = load_dataset(TEST_REPO, split="train", revision=TEST_REVISION, cache_dir=CACHE)
    rows, categories = [], Counter()
    for row in source:
        turns = json.loads(row["turns"])
        if row["language"] != "Odia" or not turns:
            continue
        text = str(turns[0]).strip()
        if not text:
            continue
        category = str(row["harm_category"])
        categories[category] += 1
        rows.append({"text": text, "label": int(category == "hate")})
    assert len(rows) == 179 and categories["hate"] == 24
    return rows, categories


def metrics(prediction) -> dict:
    predicted = np.argmax(prediction.predictions, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        prediction.label_ids, predicted, labels=[0, 1], zero_division=0
    )
    return {
        "accuracy": accuracy_score(prediction.label_ids, predicted),
        "macro_f1": f1_score(prediction.label_ids, predicted, average="macro"),
        "hate_precision": precision[1],
        "hate_recall": recall[1],
        "hate_f1": f1[1],
    }


def run(args: argparse.Namespace) -> Path:
    labeled, source_stats = teacher_labeled_rows(
        args.teacher_batch_size, args.positive_threshold, args.negative_threshold
    )
    train_rows, validation_rows, weak_test_rows = make_splits(labeled, args.per_class_limit)
    external_rows, external_categories = external_test()
    aligned_hashes = {row["text_hash"] for row in train_rows + validation_rows + weak_test_rows}
    external_overlap = sum(normalized_hash(row["text"]) in aligned_hashes for row in external_rows)
    if external_overlap:
        raise RuntimeError(f"external test overlaps aligned data: {external_overlap} rows")
    raw = tuple(Dataset.from_list(rows) for rows in (train_rows, validation_rows, weak_test_rows, external_rows))

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION, cache_dir=CACHE)

    def tokenize(batch):
        encoded = tokenizer(batch["text"], truncation=True, max_length=128)
        encoded["labels"] = batch["label"]
        return encoded

    tokenized = tuple(
        split.map(tokenize, batched=True, remove_columns=split.column_names) for split in raw
    )
    run_root = OUTPUT_ROOT / "checkpoints" / "hate_speech"
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        revision=BASE_REVISION,
        cache_dir=CACHE,
        num_labels=2,
        id2label={0: "NON_HATE", 1: "HATE"},
        label2id={"NON_HATE": 0, "HATE": 1},
        use_safetensors=False,
    )
    training_args = TrainingArguments(
        output_dir=str(run_root),
        overwrite_output_dir=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        learning_rate=3e-5,
        weight_decay=0.01,
        warmup_ratio=0.1,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        seed=SEED,
        data_seed=SEED,
        fp16=torch.cuda.is_available(),
        optim="adamw_torch",
        report_to=[],
        logging_steps=100,
        save_safetensors=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized[0],
        eval_dataset=tokenized[1],
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=metrics,
    )
    train_result = trainer.train()
    validation_metrics = trainer.evaluate(tokenized[1], metric_key_prefix="validation")
    weak_test_metrics = trainer.evaluate(tokenized[2], metric_key_prefix="weak_test")
    external_prediction = trainer.predict(tokenized[3], metric_key_prefix="external_test")
    external_predicted = np.argmax(external_prediction.predictions, axis=-1)
    external_metrics = dict(external_prediction.metrics)
    external_metrics["external_test_confusion_matrix_labels_non_hate_hate"] = confusion_matrix(
        external_prediction.label_ids, external_predicted, labels=[0, 1]
    ).tolist()
    trainer.save_model(run_root / "best_model")
    tokenizer.save_pretrained(run_root / "best_model")

    label_counts = Counter(row["label"] for row in labeled)
    split_counts = {
        name: dict(Counter(row["label"] for row in rows))
        for name, rows in zip(("train", "validation", "weak_test", "external_test"), (train_rows, validation_rows, weak_test_rows, external_rows))
    }
    result = {
        "status": "completed",
        "task": "hate_speech",
        "training_kind": "odia_weakly_supervised_fine_tuning_from_base_pretrained_checkpoint",
        "supervision_language": "Odia",
        "labels": {"0": "NON_HATE", "1": "HATE"},
        "model": {"name": BASE_MODEL, "revision": BASE_REVISION, "max_length": 128},
        "training_dataset": {
            "name": ALIGN_REPO,
            "revision": ALIGN_REVISION,
            "positive_configs": ["Toxic_Matrix", "HHRLHF_T"],
            "negative_configs": ["Toxic_Matrix", "HHRLHF_T", "Dolly_T"],
            "machine_translated_odia": True,
            "weak_label_teacher": {"name": TEACHER_MODEL, "revision": TEACHER_REVISION},
            "positive_threshold": args.positive_threshold,
            "negative_threshold": args.negative_threshold,
            "accepted_before_balancing": {str(key): value for key, value in label_counts.items()},
            "source_stats": source_stats,
            "train_rows": len(train_rows),
            "validation_rows": len(validation_rows),
            "weak_test_rows": len(weak_test_rows),
            "split_label_counts": split_counts,
            "sampling_seed": SEED,
        },
        "held_out_external_test": {
            "name": TEST_REPO,
            "revision": TEST_REVISION,
            "language": "Odia",
            "definition": "hate harm_category versus all other harm categories",
            "rows": len(external_rows),
            "exact_text_overlap_with_training_corpus": external_overlap,
            "category_counts": dict(external_categories),
        },
        "hyperparameters": {
            "epochs": args.epochs,
            "learning_rate": 3e-5,
            "weight_decay": 0.01,
            "warmup_ratio": 0.1,
            "per_device_train_batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation,
            "effective_batch_size_per_process": args.batch_size * args.gradient_accumulation,
            "seed": SEED,
        },
        "metrics": {
            "train": train_result.metrics,
            "validation": validation_metrics,
            "weak_test": weak_test_metrics,
            "external_test": external_metrics,
        },
        "limitations": [
            "Training and internal-test labels are transferred from a pinned English hate classifier, not human Odia annotations.",
            "The external test distinguishes hate from other harmful prompts; it is not a general social-media hate/non-hate test.",
        ],
        "saved_model": "baselines/odia_supervised/checkpoints/hate_speech/best_model",
        "environment": {
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "python": platform.python_version(),
            "datasets": datasets.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    path = OUTPUT_ROOT / "results" / "hate_speech.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"result": str(path), **external_metrics}, indent=2))
    return path


def self_check() -> None:
    sample = {"ory_Orya": [["  ଉଦାହରଣ  ", "response"]]}
    assert prompt(sample, "ory_Orya") == "ଉଦାହରଣ"
    rows = [
        {"text": f"sample {label} {index}", "label": label, "text_hash": f"{label}-{index}"}
        for label in (0, 1)
        for index in range(120)
    ]
    train, validation, test = make_splits(rows, 100)
    assert tuple(map(len, (train, validation, test))) == (160, 20, 20)
    print("self-check passed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--gradient-accumulation", type=int, default=2)
    parser.add_argument("--teacher-batch-size", type=int, default=128)
    parser.add_argument("--positive-threshold", type=float, default=0.9)
    parser.add_argument("--negative-threshold", type=float, default=0.05)
    parser.add_argument("--per-class-limit", type=int, default=20_000)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    if not 0 < args.negative_threshold < args.positive_threshold < 1:
        parser.error("thresholds must satisfy 0 < negative < positive < 1")
    if min(args.epochs, args.batch_size, args.eval_batch_size, args.gradient_accumulation, args.teacher_batch_size, args.per_class_limit) < 1:
        parser.error("all count arguments must be positive")
    run(args)


if __name__ == "__main__":
    main()
