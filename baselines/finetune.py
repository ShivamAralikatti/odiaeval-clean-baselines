#!/usr/bin/env python3
"""Fine-tune base IndicBERTv2, select on validation, and test once on Odia."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import platform
import random
import zipfile
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "true")

import datasets
import numpy as np
import sklearn
import torch
import transformers
from datasets import Dataset, load_dataset
from huggingface_hub import hf_hub_download
from seqeval.metrics import accuracy_score as token_accuracy
from seqeval.metrics import f1_score as entity_f1
from seqeval.metrics import precision_score as entity_precision
from seqeval.metrics import recall_score as entity_recall
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "data" / "hf"
OUTPUT_ROOT = ROOT / "finetuning"
ODIA_OUTPUT_ROOT = ROOT / "odia_supervised"
MATCHED_OUTPUT_ROOT = ROOT / "matched_finetuning"
INDISENTIMENT140_OUTPUT_ROOT = ROOT / "indisentiment140_matched"
BASE_MODEL = "ai4bharat/IndicBERTv2-MLM-only"
BASE_REVISION = "8598f13fe52443bc3fc054fcd665944560145b5c"
SMOKE_MODEL = "prajjwal1/bert-tiny"
SMOKE_REVISION = "6f75de8b60a9f8a2fdf7b69cbd86d9e64bcb3837"
NER_LABELS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]
NER_TO_ID = {label: index for index, label in enumerate(NER_LABELS)}
MATCHED_LIMITS = {
    "sentiment": (124, 32, None),
    "xnli": (392_702, 2_490, None),
    "ner": (20_000, 993, None),
}
INDISENTIMENT140_LIMITS = (160_000, 4_000, None)
INDISENTIMENT140 = {
    "repo": "saurabh1003/IndiSentiment140",
    "revision": "a7a8aec746ca98e2db0795e67fdb438616e2d1e6",
    "file": "IndiSentiment140.zip",
    "member": "IndiSentiment140/indi_sentiment_140_en_or.csv",
}

TASKS = {
    "sentiment": {
        "train_repo": "mteb/amazon_reviews_multi",
        "train_revision": "c379a6705fec24a2493fa68e011692605f44e119",
        "train_file": "en/train.jsonl",
        "validation_file": "en/validation.jsonl",
        "test_repo": "ai4bharat/IndicSentiment",
        "test_revision": "dc8f3f66886531c6897fedffca1e938a68fc5013",
        "test_file": "data/test/or.json",
        "odia_train_file": "data/validation/or.json",
        "epochs": 5,
        "num_labels": 2,
        "best_metric": "accuracy",
    },
    "xnli": {
        "train_repo": "facebook/xnli",
        "train_revision": "b8dd5d7af51114dbda02c0e3f6133f332186418e",
        "train_file": "en/train-00000-of-00001.parquet",
        "validation_file": "en/validation-00000-of-00001.parquet",
        "test_repo": "Divyanshu/indicxnli",
        "test_revision": "7092c27872e919f31d0496fb8b9c47bd2cba3f6c",
        "test_file": "forward/test/xnli_or.json",
        "odia_train_file": "forward/train/xnli_or.json",
        "odia_validation_file": "forward/dev/xnli_or.json",
        "epochs": 5,
        "num_labels": 3,
        "best_metric": "accuracy",
    },
    "ner": {
        "train_repo": "google/xtreme",
        "train_revision": "ec5f1f46e9af79639a90684a7a70a956c4998f04",
        "train_file": "PAN-X.en/train-00000-of-00001.parquet",
        "validation_file": "PAN-X.en/validation-00000-of-00001.parquet",
        "test_repo": "ai4bharat/naamapadam",
        "test_revision": "9d4f21ac57d11ed4f9ea64854fdc9f5618e61acc",
        "test_file": "data/or_IndicNER_v1.0.zip",
        "epochs": 10,
        "num_labels": len(NER_LABELS),
        "best_metric": "f1",
    },
}


def download(repo: str, revision: str, filename: str) -> Path:
    return Path(
        hf_hub_download(
            repo,
            filename,
            repo_type="dataset",
            revision=revision,
            cache_dir=CACHE,
        )
    )


def limited(dataset: Dataset, maximum: int | None, seed: int | None = None) -> Dataset:
    if not maximum or len(dataset) <= maximum:
        return dataset
    sampled = dataset.shuffle(seed=seed) if seed is not None else dataset
    return sampled.select(range(maximum))


def raw_splits(
    task: str,
    limits: tuple[int | None, int | None, int | None],
    sample_seed: int | None = None,
) -> tuple[Dataset, Dataset, Dataset]:
    spec = TASKS[task]
    train_path = download(spec["train_repo"], spec["train_revision"], spec["train_file"])
    validation_path = download(spec["train_repo"], spec["train_revision"], spec["validation_file"])
    loader = "json" if train_path.suffix == ".jsonl" else "parquet"
    train = load_dataset(loader, data_files=str(train_path), split="train", cache_dir=CACHE)
    validation = load_dataset(loader, data_files=str(validation_path), split="train", cache_dir=CACHE)

    if task == "sentiment":
        columns = train.column_names
        train = train.filter(lambda row: row["label"] != 2).map(
            lambda row: {"text": row["text"], "label": int(row["label"] > 2)}, remove_columns=columns
        )
        columns = validation.column_names
        validation = validation.filter(lambda row: row["label"] != 2).map(
            lambda row: {"text": row["text"], "label": int(row["label"] > 2)}, remove_columns=columns
        )
        test_path = download(spec["test_repo"], spec["test_revision"], spec["test_file"])
        test_rows = [json.loads(line) for line in test_path.read_text().splitlines() if line.strip()]
        test = Dataset.from_list([
            {"text": row["INDIC REVIEW"], "label": int(row["LABEL"] == "Positive")}
            for row in test_rows
            if sample_seed is None or row["LABEL"] in {"Negative", "Positive"}
        ])
    elif task == "xnli":
        train = train.remove_columns([name for name in train.column_names if name not in {"premise", "hypothesis", "label"}])
        validation = validation.remove_columns(
            [name for name in validation.column_names if name not in {"premise", "hypothesis", "label"}]
        )
        test_path = download(spec["test_repo"], spec["test_revision"], spec["test_file"])
        test = Dataset.from_list(json.loads(test_path.read_text())["test"])
    else:
        train = train.remove_columns([name for name in train.column_names if name not in {"tokens", "ner_tags"}])
        validation = validation.remove_columns(
            [name for name in validation.column_names if name not in {"tokens", "ner_tags"}]
        )
        test_path = download(spec["test_repo"], spec["test_revision"], spec["test_file"])
        with zipfile.ZipFile(test_path) as archive:
            rows = [json.loads(line) for line in archive.read("or_test.json").splitlines() if line]
        test = Dataset.from_list(
            [{"tokens": row["words"], "ner_tags": [NER_TO_ID[label] for label in row["ner"]]} for row in rows]
        )

    result = tuple(
        limited(split, maximum, sample_seed)
        for split, maximum in zip((train, validation, test), limits)
    )
    assert all(len(split) > 0 for split in result)
    return result


def odia_raw_splits(
    task: str,
    limits: tuple[int | None, int | None, int | None],
    sample_seed: int | None = None,
) -> tuple[Dataset, Dataset, Dataset]:
    spec = TASKS[task]
    if task == "sentiment":
        source_path = download(spec["test_repo"], spec["test_revision"], spec["odia_train_file"])
        source_rows = [json.loads(line) for line in source_path.read_text().splitlines() if line.strip()]
        rows = [
            {"text": row["INDIC REVIEW"], "label": int(row["LABEL"] == "Positive")}
            for row in source_rows
            if row["LABEL"] in {"Negative", "Positive"}
        ]
        train_rows, validation_rows = train_test_split(
            rows,
            test_size=0.2,
            random_state=42,
            stratify=[row["label"] for row in rows],
        )
        train, validation = Dataset.from_list(train_rows), Dataset.from_list(validation_rows)
        test_path = download(spec["test_repo"], spec["test_revision"], spec["test_file"])
        test_rows = [json.loads(line) for line in test_path.read_text().splitlines() if line.strip()]
        test = Dataset.from_list(
            [
                {"text": row["INDIC REVIEW"], "label": int(row["LABEL"] == "Positive")}
                for row in test_rows
                if row["LABEL"] in {"Negative", "Positive"}
            ]
        )
    elif task == "xnli":
        train_path = download(spec["test_repo"], spec["test_revision"], spec["odia_train_file"])
        validation_path = download(
            spec["test_repo"], spec["test_revision"], spec["odia_validation_file"]
        )
        test_path = download(spec["test_repo"], spec["test_revision"], spec["test_file"])
        train = Dataset.from_list(json.loads(train_path.read_text())["train"])
        validation = Dataset.from_list(json.loads(validation_path.read_text())["validation"])
        test = Dataset.from_list(json.loads(test_path.read_text())["test"])
    else:
        archive_path = download(spec["test_repo"], spec["test_revision"], spec["test_file"])
        with zipfile.ZipFile(archive_path) as archive:
            def read_ner(filename: str) -> Dataset:
                rows = [json.loads(line) for line in archive.read(filename).splitlines() if line]
                return Dataset.from_list(
                    [
                        {"tokens": row["words"], "ner_tags": [NER_TO_ID[label] for label in row["ner"]]}
                        for row in rows
                    ]
                )

            train = read_ner("or_train.json")
            validation = read_ner("or_val.json")
            test = read_ner("or_test.json")

    result = tuple(
        limited(split, maximum, sample_seed)
        for split, maximum in zip((train, validation, test), limits)
    )
    assert all(len(split) > 0 for split in result)
    return result


def indisentiment140_splits(
    limits: tuple[int | None, int | None, int | None], seed: int = 42
) -> tuple[Dataset, Dataset, Dataset]:
    train_size, validation_size, _ = limits
    assert train_size and validation_size and train_size % 2 == validation_size % 2 == 0
    per_label = (train_size + validation_size) // 2
    samples: dict[int, list[dict]] = {0: [], 1: []}
    seen = {0: 0, 1: 0}
    rng = random.Random(seed)
    archive_path = download(
        INDISENTIMENT140["repo"], INDISENTIMENT140["revision"], INDISENTIMENT140["file"]
    )
    with zipfile.ZipFile(archive_path) as archive, archive.open(INDISENTIMENT140["member"]) as source:
        for row_number, row in enumerate(csv.DictReader(io.TextIOWrapper(source, encoding="utf-8")), 2):
            if row.get("sentiment") not in {"0", "4"} or not (text := (row.get("text") or "").strip()):
                continue
            label = int(row["sentiment"] == "4")
            seen[label] += 1
            candidate = {"text": text, "label": label, "source_row": row_number}
            if len(samples[label]) < per_label:
                samples[label].append(candidate)
            elif (position := rng.randrange(seen[label])) < per_label:
                samples[label][position] = candidate

    assert all(len(rows) == per_label for rows in samples.values())
    train_per_label = train_size // 2
    train_rows, validation_rows = [], []
    for label, rows in samples.items():
        random.Random(seed + label).shuffle(rows)
        train_rows.extend(rows[:train_per_label])
        validation_rows.extend(rows[train_per_label:])
    random.Random(seed).shuffle(train_rows)
    random.Random(seed + 1).shuffle(validation_rows)

    test_path = download(TASKS["sentiment"]["test_repo"], TASKS["sentiment"]["test_revision"], TASKS["sentiment"]["test_file"])
    test_rows = [json.loads(line) for line in test_path.read_text().splitlines() if line.strip()]
    test = limited(Dataset.from_list([
        {"text": row["INDIC REVIEW"], "label": int(row["LABEL"] == "Positive")}
        for row in test_rows
        if row["LABEL"] in {"Negative", "Positive"}
    ]), limits[2], seed)
    result = Dataset.from_list(train_rows), Dataset.from_list(validation_rows), test
    assert tuple(map(len, result)) == (train_size, validation_size, limits[2] or 998)
    return result


def tokenize_splits(task: str, tokenizer, raw: tuple[Dataset, Dataset, Dataset]):
    if task == "ner":
        def tokenize(batch):
            encoded = tokenizer(
                batch["tokens"], is_split_into_words=True, truncation=True, max_length=128
            )
            aligned = []
            for index, labels in enumerate(batch["ner_tags"]):
                aligned.append([-100 if word is None else labels[word] for word in encoded.word_ids(index)])
            encoded["labels"] = aligned
            return encoded
    else:
        def tokenize(batch):
            second = batch["hypothesis"] if task == "xnli" else None
            first = batch["premise"] if task == "xnli" else batch["text"]
            encoded = tokenizer(first, second, truncation=True, max_length=128)
            encoded["labels"] = batch["label"]
            return encoded

    tokenized = tuple(split.map(tokenize, batched=True, remove_columns=split.column_names) for split in raw)
    assert all("input_ids" in split.column_names and "labels" in split.column_names for split in tokenized)
    return tokenized


def sequence_metrics(prediction) -> dict:
    predicted = np.argmax(prediction.predictions, axis=-1)
    return {
        "accuracy": accuracy_score(prediction.label_ids, predicted),
        "macro_f1": f1_score(prediction.label_ids, predicted, average="macro"),
    }


def ner_metrics(prediction) -> dict:
    predicted = np.argmax(prediction.predictions, axis=-1)
    references = [
        [NER_LABELS[label] for label in labels if label != -100] for labels in prediction.label_ids
    ]
    predictions = [
        [NER_LABELS[value] for value, label in zip(values, labels) if label != -100]
        for values, labels in zip(predicted, prediction.label_ids)
    ]
    return {
        "precision": entity_precision(references, predictions),
        "recall": entity_recall(references, predictions),
        "f1": entity_f1(references, predictions),
        "accuracy": token_accuracy(references, predictions),
    }


def run(args: argparse.Namespace) -> Path:
    spec = TASKS[args.task]
    smoke = args.smoke
    matched = args.matched_comparison
    indisentiment140 = args.indisentiment140_comparison
    odia_supervised = args.supervision_language == "odia"
    model_name = SMOKE_MODEL if smoke else (args.model or BASE_MODEL)
    model_revision = SMOKE_REVISION if smoke else (args.model_revision or BASE_REVISION)
    limits = (
        (16, 8, 8)
        if smoke
        else INDISENTIMENT140_LIMITS
        if indisentiment140
        else MATCHED_LIMITS[args.task]
        if matched
        else (args.max_train, args.max_validation, args.max_test)
    )
    epochs = 1 if smoke else (args.epochs or spec["epochs"])
    batch_size = 2 if smoke else args.batch_size
    gradient_accumulation = 1 if smoke else args.gradient_accumulation
    output_root = (
        INDISENTIMENT140_OUTPUT_ROOT / args.supervision_language
        if indisentiment140
        else MATCHED_OUTPUT_ROOT / args.supervision_language
        if matched
        else ODIA_OUTPUT_ROOT
        if odia_supervised
        else OUTPUT_ROOT
    )
    run_root = output_root / ("smoke" if smoke else "checkpoints") / args.task
    result_path = output_root / ("smoke" if smoke else "results") / f"{args.task}.json"

    raw = (
        indisentiment140_splits(limits)
        if indisentiment140 and odia_supervised
        else (odia_raw_splits if odia_supervised else raw_splits)(
            args.task, limits, 42 if matched or indisentiment140 else None
        )
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=model_revision, cache_dir=CACHE)
    tokenized = tokenize_splits(args.task, tokenizer, raw)
    model_class = AutoModelForTokenClassification if args.task == "ner" else AutoModelForSequenceClassification
    model_options = {"num_labels": spec["num_labels"]}
    if args.task == "ner":
        model_options.update(id2label=dict(enumerate(NER_LABELS)), label2id=NER_TO_ID)
    model = model_class.from_pretrained(
        model_name,
        revision=model_revision,
        cache_dir=CACHE,
        use_safetensors=False,
        **model_options,
    )
    training_args = TrainingArguments(
        output_dir=str(run_root),
        overwrite_output_dir=not bool(args.resume_from_checkpoint),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        learning_rate=3e-5,
        weight_decay=0.01,
        warmup_ratio=0.1,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=args.eval_batch_size if not smoke else 2,
        gradient_accumulation_steps=gradient_accumulation,
        load_best_model_at_end=True,
        metric_for_best_model=spec["best_metric"],
        greater_is_better=True,
        seed=42,
        data_seed=42,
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
        data_collator=(
            DataCollatorForTokenClassification(tokenizer)
            if args.task == "ner"
            else DataCollatorWithPadding(tokenizer)
        ),
        compute_metrics=ner_metrics if args.task == "ner" else sequence_metrics,
    )
    train_result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    validation_metrics = trainer.evaluate(tokenized[1], metric_key_prefix="validation")
    test_metrics = trainer.evaluate(tokenized[2], metric_key_prefix="test")
    trainer.save_model(run_root / "best_model")
    tokenizer.save_pretrained(run_root / "best_model")

    result = {
        "status": "smoke_test" if smoke else "completed",
        "training_kind": (
            "odia_supervised_fine_tuning_from_base_pretrained_checkpoint"
            if odia_supervised
            else "fine_tuning_from_base_pretrained_checkpoint"
        ),
        "supervision_language": "Odia" if odia_supervised else "English",
        "comparison": (
            {
                "kind": "matched_sample_size_indisentiment140",
                "sampling_seed": 42,
                "machine_translated_odia_training_data": True,
            }
            if indisentiment140
            else {"kind": "matched_sample_size", "sampling_seed": 42}
            if matched
            else None
        ),
        "task": args.task,
        "model": {"name": model_name, "revision": model_revision, "max_length": 128},
        "training_dataset": {
            "name": INDISENTIMENT140["repo"] if indisentiment140 and odia_supervised else spec["test_repo"] if odia_supervised else spec["train_repo"],
            "revision": INDISENTIMENT140["revision"] if indisentiment140 and odia_supervised else spec["test_revision"] if odia_supervised else spec["train_revision"],
            "train_file": (
                INDISENTIMENT140["member"]
                if indisentiment140 and odia_supervised
                else spec.get("odia_train_file", spec["test_file"])
                if odia_supervised
                else spec["train_file"]
            ),
            "validation_file": (
                INDISENTIMENT140["member"]
                if indisentiment140 and odia_supervised
                else spec.get("odia_validation_file", spec.get("odia_train_file", spec["test_file"]))
                if odia_supervised
                else spec["validation_file"]
            ),
            "train_rows": len(raw[0]),
            "validation_rows": len(raw[1]),
        },
        "held_out_test": {
            "language": "Odia",
            "name": spec["test_repo"],
            "revision": spec["test_revision"],
            "file": spec["test_file"],
            "rows": len(raw[2]),
        },
        "hyperparameters": {
            "epochs": epochs,
            "learning_rate": 3e-5,
            "weight_decay": 0.01,
            "warmup_ratio": 0.1,
            "per_device_train_batch_size": batch_size,
            "gradient_accumulation_steps": gradient_accumulation,
            "effective_batch_size_per_process": batch_size * gradient_accumulation,
            "seed": 42,
        },
        "metrics": {
            "train": train_result.metrics,
            "validation": validation_metrics,
            "test": test_metrics,
        },
        "saved_model": str(
            Path("baselines")
            / output_root.relative_to(ROOT)
            / "checkpoints"
            / args.task
            / "best_model"
        ),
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
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"result": str(result_path), **test_metrics}, indent=2))
    return result_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--model", help="Override the base model for a non-smoke run")
    parser.add_argument("--model-revision", help="Pinned revision for --model")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--max-train", type=int)
    parser.add_argument("--max-validation", type=int)
    parser.add_argument("--max-test", type=int)
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument(
        "--supervision-language",
        choices=("english", "odia"),
        default="english",
        help="Use English task training data or the available labeled Odia splits",
    )
    parser.add_argument(
        "--matched-comparison",
        action="store_true",
        help="Use deterministic seed-42 samples matched to the smaller language split",
    )
    parser.add_argument(
        "--indisentiment140-comparison",
        action="store_true",
        help="Run the 160k/4k matched English-Amazon versus machine-translated Odia sentiment experiment",
    )
    parser.add_argument("--smoke", action="store_true", help="Run 16 tiny training examples for pipeline validation")
    args = parser.parse_args()
    for name in ("epochs", "batch_size", "eval_batch_size", "gradient_accumulation", "max_train", "max_validation", "max_test"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if bool(args.model) != bool(args.model_revision):
        parser.error("--model and --model-revision must be supplied together")
    if args.indisentiment140_comparison and args.task != "sentiment":
        parser.error("--indisentiment140-comparison is only valid for sentiment")
    if args.indisentiment140_comparison and args.matched_comparison:
        parser.error("choose only one comparison mode")
    run(args)


if __name__ == "__main__":
    main()
