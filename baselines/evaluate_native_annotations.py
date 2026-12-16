#!/usr/bin/env python3
"""Evaluate frozen Odia-supervised checkpoints on labeled native annotations."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import fasttext
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from transformers import AutoModelForSequenceClassification, AutoModelForTokenClassification, AutoTokenizer


PLACEHOLDER_HYPOTHESES = {"a", "b", "c", "1"}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def release(*objects) -> None:
    for obj in objects:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def sequence_predictions(checkpoint: Path, first: list[str], second: list[str] | None = None) -> list[int]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint).to(device).eval()
    predictions: list[int] = []
    with torch.inference_mode():
        for start in range(0, len(first), 64):
            stop = start + 64
            encoded = tokenizer(
                first[start:stop], second[start:stop] if second else None,
                padding=True, truncation=True, max_length=128, return_tensors="pt",
            )
            encoded = {name: value.to(device) for name, value in encoded.items()}
            predictions.extend(model(**encoded).logits.argmax(-1).cpu().tolist())
    release(model, tokenizer)
    return predictions


def classification_metrics(gold: list[int], predicted: list[int], labels: list[int]) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        gold, predicted, labels=labels, zero_division=0
    )
    return {
        "rows": len(gold),
        "accuracy": accuracy_score(gold, predicted),
        "macro_f1": f1_score(gold, predicted, labels=labels, average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(gold, predicted, labels=labels).tolist(),
        "per_class": {
            str(label): {
                "precision": precision[index], "recall": recall[index],
                "f1": f1[index], "support": int(support[index]),
            }
            for index, label in enumerate(labels)
        },
    }


def trim_span(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def decode_spans(text: str, offsets: list[list[int]], labels: list[str]) -> set[tuple[int, int, str]]:
    spans: set[tuple[int, int, str]] = set()
    active: tuple[int, int, str] | None = None
    for (start, end), label in zip(offsets, labels):
        if end <= start:
            continue
        if label == "O" or "-" not in label:
            if active:
                spans.add(active)
                active = None
            continue
        prefix, entity_type = label.split("-", 1)
        if active and entity_type == active[2] and (
            prefix == "I" or (prefix == "B" and not text[active[1]:start].strip())
        ):
            active = (active[0], end, entity_type)
        else:
            if active:
                spans.add(active)
            active = (start, end, entity_type)
    if active:
        spans.add(active)
    return {(a, b, label) for a, b, label in spans if a < b}


def has_overlap(entities: list[dict]) -> bool:
    maximum_end = -1
    for entity in sorted(entities, key=lambda item: (item["start"], item["end"])):
        if entity["start"] < maximum_end:
            return True
        maximum_end = max(maximum_end, entity["end"])
    return False


def score_spans(gold: list[set[tuple[int, int, str]]], predicted: list[set[tuple[int, int, str]]]) -> dict:
    true_positive = sum(len(reference & guess) for reference, guess in zip(gold, predicted))
    total_gold = sum(map(len, gold))
    total_predicted = sum(map(len, predicted))
    precision = true_positive / total_predicted if total_predicted else 0.0
    recall = true_positive / total_gold if total_gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "rows": len(gold), "gold_entities": total_gold, "predicted_entities": total_predicted,
        "exact_matches": true_positive, "precision": precision, "recall": recall, "f1": f1,
    }


def ner_metrics(checkpoint: Path, rows: list[dict]) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForTokenClassification.from_pretrained(checkpoint).to(device).eval()
    id2label = {int(key): value for key, value in model.config.id2label.items()}
    predicted: list[set[tuple[int, int, str]]] = []
    with torch.inference_mode():
        for start in range(0, len(rows), 32):
            batch = rows[start:start + 32]
            encoded = tokenizer(
                [row["text"] for row in batch], padding=True, truncation=True,
                max_length=128, return_offsets_mapping=True, return_tensors="pt",
            )
            offsets = encoded.pop("offset_mapping").tolist()
            model_inputs = {name: value.to(device) for name, value in encoded.items()}
            ids = model(**model_inputs).logits.argmax(-1).cpu().tolist()
            for row, row_offsets, row_ids in zip(batch, offsets, ids):
                predicted.append(decode_spans(row["text"], row_offsets, [id2label[value] for value in row_ids]))
    release(model, tokenizer)
    gold = []
    for row in rows:
        entities = set()
        for entity in row["entities"]:
            start, end = trim_span(row["text"], entity["start"], entity["end"])
            if start < end:
                entities.add((start, end, entity["label"]))
        gold.append(entities)
    compatible = [index for index, row in enumerate(rows) if not has_overlap(row["entities"])]
    return {
        "all_rows": score_spans(gold, predicted),
        "flat_bio_compatible": score_spans(
            [gold[index] for index in compatible], [predicted[index] for index in compatible]
        ),
        "excluded_overlapping_rows_from_primary_metric": len(rows) - len(compatible),
        "scoring": "exact character-span micro precision/recall/F1; whitespace trimmed",
    }


def load_result(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def gap(benchmark: float, native: float) -> float:
    return benchmark - native


def evaluate(args: argparse.Namespace) -> dict:
    data = args.data_dir
    sentiment_rows = read_jsonl(data / "01_sentiment_groups_1_8.jsonl")
    ner_rows = read_jsonl(data / "02_ner_groups_2_5.jsonl")
    nli_rows = read_jsonl(data / "03_nli_groups_3_9.jsonl")
    lid_rows = read_jsonl(data / "04_romanized_lid_group_4.jsonl")
    hate_rows = read_jsonl(data / "05_hate_speech_groups_6_7.jsonl")

    sentiment_gold = [0 if row["label"] == "negative" else 1 for row in sentiment_rows]
    sentiment_results = {}
    for name, checkpoint, result_path in (
        ("small_indicsentiment", args.sentiment_small, args.sentiment_small_result),
        ("large_indisentiment140", args.sentiment_large, args.sentiment_large_result),
    ):
        native = classification_metrics(
            sentiment_gold,
            sequence_predictions(checkpoint, [row["text"] for row in sentiment_rows]),
            [0, 1],
        )
        benchmark = load_result(result_path)["metrics"]["test"]
        sentiment_results[name] = {
            "checkpoint": str(checkpoint), "native": native,
            "benchmark": {
                "accuracy": benchmark["test_accuracy"], "macro_f1": benchmark["test_macro_f1"]
            },
            "translationese_gap": {
                "accuracy": gap(benchmark["test_accuracy"], native["accuracy"]),
                "macro_f1": gap(benchmark["test_macro_f1"], native["macro_f1"]),
            },
        }

    ner_native = ner_metrics(args.ner, ner_rows)
    ner_benchmark = load_result(args.ner_result)["metrics"]["test"]["test_f1"]

    valid_nli = [
        row for row in nli_rows
        if len(str(row.get("hypothesis", "")).strip()) > 1
        and str(row["hypothesis"]).strip().lower() not in PLACEHOLDER_HYPOTHESES
    ]
    nli_label = {"entailment": 0, "neutral": 1, "contradiction": 2}
    nli_native = classification_metrics(
        [nli_label[row["label"]] for row in valid_nli],
        sequence_predictions(
            args.xnli, [row["text"] for row in valid_nli], [row["hypothesis"] for row in valid_nli]
        ),
        [0, 1, 2],
    )
    nli_text_only = classification_metrics(
        [nli_label[row["label"]] for row in nli_rows],
        sequence_predictions(args.xnli, [row["text"] for row in nli_rows]),
        [0, 1, 2],
    )
    nli_benchmark = load_result(args.xnli_result)["metrics"]["test"]

    valid_lid = [row for row in lid_rows if row.get("quality") == "valid_odia"]
    lid_model = fasttext.load_model(str(args.lid))
    lid_labels, _ = lid_model.predict([row["text"].replace("\n", " ") for row in valid_lid])
    lid_predicted = [labels[0].removeprefix("__label__") for labels in lid_labels]
    native_lid = {
        "rows": len(valid_lid),
        "odia_recall": sum(label == "Oriya" for label in lid_predicted) / len(valid_lid),
        "by_variant": {},
    }
    for variant in sorted({row["variant"] for row in valid_lid}):
        indices = [index for index, row in enumerate(valid_lid) if row["variant"] == variant]
        native_lid["by_variant"][variant] = {
            "rows": len(indices),
            "odia_recall": sum(lid_predicted[index] == "Oriya" for index in indices) / len(indices),
        }
    lid_reference = load_result(args.lid_result)
    test = lid_reference["held_out_test"]
    test_path = Path(hf_hub_download(
        test["name"], test["file"], repo_type="dataset", revision=test["revision"], cache_dir=args.cache_dir
    ))
    with zipfile.ZipFile(test_path) as archive:
        benchmark_rows = json.loads(archive.read("bhasha-abhijnaanam.json"))["data"]
    benchmark_odia = [
        row["romanized sentence"].replace("\n", " ") for row in benchmark_rows
        if row["language"] == "Oriya" and row["romanized sentence"].strip()
    ]
    benchmark_labels, _ = lid_model.predict(benchmark_odia)
    benchmark_lid_recall = sum(
        labels[0].removeprefix("__label__") == "Oriya" for labels in benchmark_labels
    ) / len(benchmark_odia)
    del lid_model

    hate_gold = [1 if row["label"] == "hateful" else 0 for row in hate_rows]
    hate_native = classification_metrics(
        hate_gold, sequence_predictions(args.hate, [row["text"] for row in hate_rows]), [0, 1]
    )
    hate_reference = load_result(args.hate_result)["metrics"]["weak_test"]

    files = sorted(data.glob("*.jsonl"))
    return {
        "status": "completed",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_policy": "frozen checkpoints; inference only; no tuning on native annotations",
        "inputs": {path.name: {"rows": len(read_jsonl(path)), "sha256": sha256(path)} for path in files},
        "sentiment": sentiment_results,
        "ner": {
            "checkpoint": str(args.ner), "native": ner_native,
            "benchmark": {"entity_f1": ner_benchmark},
            "benchmark_to_native_domain_gap": {
                "entity_f1": gap(ner_benchmark, ner_native["flat_bio_compatible"]["f1"])
            },
            "translationese_gap_note": "N/A: Naamapadam supervision/test is native Odia; this is primarily a domain/register gap.",
        },
        "nli": {
            "checkpoint": str(args.xnli), "input_rows": len(nli_rows),
            "valid_pairs": len(valid_nli), "invalid_placeholder_hypotheses": len(nli_rows) - len(valid_nli),
            "native": nli_native,
            "single_text_diagnostic": nli_text_only,
            "single_text_diagnostic_note": (
                "Not an NLI score: the checkpoint was trained with separate premise and hypothesis inputs, "
                "while these rows contain no recoverable pair boundary."
            ),
            "benchmark": {
                "accuracy": nli_benchmark["test_accuracy"], "macro_f1": nli_benchmark["test_macro_f1"]
            },
            "translationese_gap": None,
            "translationese_gap_note": "Not reportable: only one valid native premise-hypothesis pair.",
        },
        "romanized_lid": {
            "checkpoint": str(args.lid), "input_rows": len(lid_rows),
            "valid_odia_rows": len(valid_lid), "rejected_rows": len(lid_rows) - len(valid_lid),
            "native": native_lid,
            "benchmark": {
                **lid_reference["metrics"], "odia_recall": benchmark_lid_recall,
                "odia_rows": len(benchmark_odia),
            },
            "translationese_gap": {"odia_recall": gap(benchmark_lid_recall, native_lid["odia_recall"])},
            "metric_note": "Recall gap only: the native annotations contain Odia positives but no gold non-Odia classes.",
        },
        "hate_speech": {
            "checkpoint": str(args.hate),
            "label_mapping": {"hateful": "HATE", "offensive": "NON_HATE", "neither": "NON_HATE"},
            "native_label_counts": dict(Counter(row["label"] for row in hate_rows)),
            "native": hate_native,
            "benchmark": {
                "accuracy": hate_reference["weak_test_accuracy"],
                "macro_f1": hate_reference["weak_test_macro_f1"],
                "hate_f1": hate_reference["weak_test_hate_f1"],
            },
            "translationese_gap": {
                "accuracy": gap(hate_reference["weak_test_accuracy"], hate_native["accuracy"]),
                "macro_f1": gap(hate_reference["weak_test_macro_f1"], hate_native["macro_f1"]),
                "hate_f1": gap(hate_reference["weak_test_hate_f1"], hate_native["per_class"]["1"]["f1"]),
            },
            "caution": "Only 10 hateful rows; the file also contains non-Odia/uncertain-language comments.",
        },
        "environment": {"device": "cuda" if torch.cuda.is_available() else "cpu"},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sentiment-small", type=Path, required=True)
    parser.add_argument("--sentiment-large", type=Path, required=True)
    parser.add_argument("--ner", type=Path, required=True)
    parser.add_argument("--xnli", type=Path, required=True)
    parser.add_argument("--lid", type=Path, required=True)
    parser.add_argument("--hate", type=Path, required=True)
    parser.add_argument("--sentiment-small-result", type=Path, required=True)
    parser.add_argument("--sentiment-large-result", type=Path, required=True)
    parser.add_argument("--ner-result", type=Path, required=True)
    parser.add_argument("--xnli-result", type=Path, required=True)
    parser.add_argument("--lid-result", type=Path, required=True)
    parser.add_argument("--hate-result", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "huggingface")
    args = parser.parse_args()
    result = evaluate(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "status": result["status"]}, indent=2))


if __name__ == "__main__":
    main()
