#!/usr/bin/env python3
"""Reproduce Group 2's selected Naamapadam Odia NER run."""
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from huggingface_hub import hf_hub_download
from seqeval.metrics import f1_score, precision_score, recall_score
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
    set_seed,
)


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUT = ROOT / "output"
MODEL = "ai4bharat/IndicBERTv2-MLM-only"
MODEL_REVISION = "8598f13fe52443bc3fc054fcd665944560145b5c"
DATASET = "ai4bharat/naamapadam"
DATASET_REVISION = "9d4f21ac57d11ed4f9ea64854fdc9f5618e61acc"
LABELS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]
LABEL2ID = {label: index for index, label in enumerate(LABELS)}
SEED = 42
MAX_LENGTH = 128


def load_rows(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def prepare_data():
    DATA.mkdir(parents=True, exist_ok=True)
    archive_path = Path(
        hf_hub_download(
            DATASET,
            "data/or_IndicNER_v1.0.zip",
            repo_type="dataset",
            revision=DATASET_REVISION,
            cache_dir=DATA / "hf",
        )
    )
    with zipfile.ZipFile(archive_path) as archive:
        expected = {"or_train.json", "or_val.json", "or_test.json"}
        members = {Path(name).name: name for name in archive.namelist()}
        if not expected.issubset(members):
            raise RuntimeError(f"Naamapadam archive is missing: {expected - set(members)}")
        for filename in expected:
            destination = DATA / filename
            destination.write_bytes(archive.read(members[filename]))
    splits = {name: load_rows(DATA / filename) for name, filename in {
        "train": "or_train.json", "validation": "or_val.json", "test": "or_test.json"
    }.items()}
    counts = {name: len(rows) for name, rows in splits.items()}
    if counts != {"train": 196_793, "validation": 993, "test": 994}:
        raise RuntimeError(f"unexpected split counts: {counts}")
    return splits


def main():
    set_seed(SEED)
    splits = prepare_data()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)

    def encode(examples):
        encoded = tokenizer(
            examples["words"], is_split_into_words=True, truncation=True, max_length=MAX_LENGTH
        )
        labels = []
        for batch_index, tags in enumerate(examples["ner"]):
            previous = None
            aligned = []
            for word_index in encoded.word_ids(batch_index=batch_index):
                if word_index is None or word_index == previous:
                    aligned.append(-100)
                else:
                    aligned.append(LABEL2ID[tags[word_index]])
                previous = word_index
            labels.append(aligned)
        encoded["labels"] = labels
        return encoded

    tokenized = {}
    for name, rows in splits.items():
        dataset = Dataset.from_list(rows)
        tokenized[name] = dataset.map(encode, batched=True, remove_columns=dataset.column_names)

    def metrics(prediction):
        predictions = np.argmax(prediction.predictions, axis=2)
        gold, predicted = [], []
        for row_predictions, row_labels in zip(predictions, prediction.label_ids):
            gold.append([LABELS[label] for label in row_labels if label != -100])
            predicted.append([
                LABELS[pred] for pred, label in zip(row_predictions, row_labels) if label != -100
            ])
        return {
            "precision": precision_score(gold, predicted, zero_division=0),
            "recall": recall_score(gold, predicted, zero_division=0),
            "f1": f1_score(gold, predicted, zero_division=0),
        }

    arguments = TrainingArguments(
        output_dir=str(OUTPUT / "checkpoints"),
        num_train_epochs=10,
        learning_rate=2e-5,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=64,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        seed=SEED,
        report_to="none",
        fp16=torch.cuda.is_available(),
    )
    trainer = Trainer(
        model=AutoModelForTokenClassification.from_pretrained(
            MODEL,
            revision=MODEL_REVISION,
            num_labels=len(LABELS),
            id2label=dict(enumerate(LABELS)),
            label2id=LABEL2ID,
        ),
        args=arguments,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=DataCollatorForTokenClassification(tokenizer),
        compute_metrics=metrics,
    )
    trainer.train()
    test_metrics = trainer.evaluate(tokenized["test"], metric_key_prefix="test")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    trainer.save_model(OUTPUT / "best_model")
    tokenizer.save_pretrained(OUTPUT / "best_model")
    record = {
        "source": "Group 2 selected efficient-pick recipe",
        "model": {"name": MODEL, "revision": MODEL_REVISION},
        "dataset": {"name": DATASET, "revision": DATASET_REVISION},
        "rows": {name: len(rows) for name, rows in splits.items()},
        "settings": {
            "seed": SEED, "epochs": 10, "learning_rate": 2e-5,
            "train_batch_size": 32, "eval_batch_size": 64, "max_length": MAX_LENGTH,
        },
        "metrics": test_metrics,
    }
    (OUTPUT / "result.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(test_metrics, indent=2))


if __name__ == "__main__":
    main()
