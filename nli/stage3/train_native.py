#!/usr/bin/env python3
"""
Native Odia NLI Fine-tuning with IndicBERTv2 (Task 3 using Task 1 settings)
Maintains the structure and training configuration of train.py, changing only
the dataset to the Native Odia training pool (with a validation split created
strictly from it) and evaluating on the unchanged Native Odia test set.

Usage:
    # Quick trial run (10 steps with validation evaluation at step 5):
    python train_native_odia.py --trial

    # Full training (3 epochs, Task 1 settings):
    python train_native_odia.py
"""

import argparse
import math
import os
import random
import numpy as np
import pandas as pd
import torch
from datasets import Dataset, DatasetDict
from sklearn.model_selection import train_test_split
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
    set_seed
)
import evaluate


LABEL_MAP = {"entailment": 0, "neutral": 1, "contradiction": 2, "0": 0, "1": 1, "2": 2}
ID2LABEL = {0: "entailment", 1: "neutral", 2: "contradiction"}


def parse_args():
    parser = argparse.ArgumentParser(description="IndicBERTv2 Native Odia NLI Trainer (Task 1 Settings)")
    parser.add_argument("--trial", action="store_true", help="Run a quick 10-step trial with evaluation")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs for full run")
    parser.add_argument("--batch_size", type=int, default=64, help="Per-device train batch size")
    parser.add_argument("--eval_batch_size", type=int, default=64, help="Per-device eval batch size")
    parser.add_argument("--grad_accum", type=int, default=1, help="Gradient accumulation steps (default 1)")
    parser.add_argument("--num_workers", type=int, default=8, help="Dataloader CPU worker processes for prefetching")
    parser.add_argument("--learning_rate", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--train_file",
        type=str,
        default="/home/rushikesh/NLP/fine_tune_with_native_odia_data/train/03_nli_groups_3_9_updated (1).jsonl",
        help="Path to Native Odia training pool (.jsonl)"
    )
    parser.add_argument(
        "--test_file",
        type=str,
        default="/home/rushikesh/NLP/fine_tune_with_native_odia_data/test/03_nli_groups_3_9_updated (2).jsonl",
        help="Path to unchanged Native Odia test file (.jsonl)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./results/native_odia_indicbertv2_task1_settings",
        help="Output directory"
    )
    return parser.parse_args()


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    set_seed(seed)


def load_native_nli_datasets(train_file, test_file, seed):
    raw_train_df = pd.read_json(train_file, lines=True)
    raw_train_df["label"] = raw_train_df["label"].map(
        lambda x: LABEL_MAP[str(x).strip().lower()]
    ).astype(int)

    # Create validation split strictly from the Native Odia training pool (group-aware by original_id)
    unique_ids = raw_train_df["original_id"].unique()
    train_ids, val_ids = train_test_split(
        unique_ids,
        test_size=0.2,
        random_state=seed,
    )
    train_df = raw_train_df[raw_train_df["original_id"].isin(train_ids)].reset_index(drop=True)
    val_df = raw_train_df[raw_train_df["original_id"].isin(val_ids)].reset_index(drop=True)
    assert len(set(train_df["premise"]) & set(val_df["premise"])) == 0, "Premise overlap between train and validation!"

    raw_test_df = pd.read_json(test_file, lines=True)
    test_df = raw_test_df.copy()
    test_df["label"] = test_df["label"].map(
        lambda x: LABEL_MAP[str(x).strip().lower()]
    ).astype(int)

    dataset = DatasetDict({
        "train": Dataset.from_pandas(train_df[["premise", "hypothesis", "label"]], preserve_index=False),
        "validation": Dataset.from_pandas(val_df[["premise", "hypothesis", "label"]], preserve_index=False),
        "test": Dataset.from_pandas(test_df[["premise", "hypothesis", "label"]], preserve_index=False),
    })
    return dataset, raw_test_df


def main():
    args = parse_args()
    set_all_seeds(args.seed)

    print("=" * 60)
    print("Native Odia NLI Fine-tuning (IndicBERTv2 - Task 1 Settings)")
    print(f"Mode: {'TRIAL (10 steps)' if args.trial else f'FULL TRAINING ({args.epochs} epochs)'}")
    print("=" * 60)

    # 1. CHECK GPU
    is_cuda = torch.cuda.is_available()
    print("CUDA available:", is_cuda)
    if is_cuda:
        print("GPU:", torch.cuda.get_device_name(0))
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"GPU memory: {round(gpu_mem, 2)} GB")

    # 2. LOAD DATASET
    print("\nLoading Native Odia NLI dataset...")
    dataset, raw_test_df = load_native_nli_datasets(args.train_file, args.test_file, args.seed)
    print(f"Train size: {len(dataset['train'])}, Validation size: {len(dataset['validation'])}, Test size: {len(dataset['test'])}")

    # 3. TOKENIZER & MODEL
    MODEL_NAME = "ai4bharat/IndicBERTv2-MLM-only"
    print(f"\nLoading tokenizer & model: {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=3,
        ignore_mismatched_sizes=True
    )

    # 4. TOKENIZE
    def tokenize_fn(examples):
        return tokenizer(
            examples["premise"],
            examples["hypothesis"],
            truncation=True,
            max_length=256
        )

    print("\nTokenizing dataset...")
    tokenized_data = dataset.map(
        tokenize_fn,
        batched=True,
        remove_columns=["premise", "hypothesis"]
    )

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # 5. METRICS
    accuracy_metric = evaluate.load("accuracy")
    precision_metric = evaluate.load("precision")
    recall_metric = evaluate.load("recall")
    f1_metric = evaluate.load("f1")

    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        if isinstance(predictions, tuple):
            predictions = predictions[0]
        predictions = np.argmax(predictions, axis=-1)

        accuracy = accuracy_metric.compute(predictions=predictions, references=labels)
        precision = precision_metric.compute(predictions=predictions, references=labels, average="weighted", zero_division=0)
        recall = recall_metric.compute(predictions=predictions, references=labels, average="weighted", zero_division=0)
        f1_weighted = f1_metric.compute(predictions=predictions, references=labels, average="weighted")
        f1_macro = f1_metric.compute(predictions=predictions, references=labels, average="macro")

        return {
            "accuracy": accuracy["accuracy"],
            "precision": precision["precision"],
            "recall": recall["recall"],
            "f1_weighted": f1_weighted["f1"],
            "f1_macro": f1_macro["f1"]
        }

    # Verify metrics function
    dummy_p = np.array([[2.0, 0.1, 0.1], [0.1, 2.0, 0.1], [0.1, 0.1, 2.0]])
    dummy_l = np.array([0, 1, 2])
    test_m = compute_metrics((dummy_p, dummy_l))
    print(f"Metrics self-test passed: {test_m}")

    # 6. TRAINING CONFIGURATION (aligned with Task 1)
    steps_per_epoch = math.ceil(len(tokenized_data["train"]) / (args.batch_size * args.grad_accum))
    total_steps = steps_per_epoch * (1 if args.trial else args.epochs)
    # Task 1 used 100 warmup steps over 18,408 total steps (~0.543%); scale proportionally for small Native Odia pool
    warmup_steps = max(1, math.ceil(total_steps * (100 / 18408)))

    use_bf16 = is_cuda and torch.cuda.is_bf16_supported()
    use_fp16 = is_cuda and not use_bf16
    use_tf32 = is_cuda and torch.cuda.get_device_capability()[0] >= 8

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        max_steps=10 if args.trial else -1,
        num_train_epochs=1 if args.trial else args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        warmup_steps=warmup_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        bf16=use_bf16,
        fp16=use_fp16,
        tf32=use_tf32,
        dataloader_num_workers=args.num_workers if is_cuda else 0,
        dataloader_pin_memory=is_cuda,
        eval_strategy="steps" if args.trial else "epoch",
        eval_steps=5 if args.trial else 500,
        save_strategy="steps" if args.trial else "epoch",
        save_steps=5 if args.trial else 500,
        save_total_limit=2,
        save_only_model=True,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        logging_steps=1 if args.trial else 5,
        seed=args.seed,
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_data["train"],
        eval_dataset=tokenized_data["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics
    )

    # 7. TRAIN
    print("\n" + "=" * 60)
    print("STARTING TRAINING")
    print("=" * 60)
    trainer.train()

    # 8. EVALUATION
    print("\n" + "=" * 60)
    print("VALIDATION RESULTS")
    print("=" * 60)
    val_res = trainer.evaluate(tokenized_data["validation"])
    print(val_res)

    print("\n" + "=" * 60)
    print("TEST RESULTS (UNCHANGED NATIVE ODIA TEST SET)")
    print("=" * 60)
    test_pred_output = trainer.predict(tokenized_data["test"], metric_key_prefix="test")
    print(test_pred_output.metrics)

    # 9. SAVE FINAL MODEL & PREDICTIONS
    final_model_path = os.path.join(args.output_dir, "final_model")
    trainer.save_model(final_model_path)
    tokenizer.save_pretrained(final_model_path)
    print(f"\nFinal model saved to: {final_model_path}")

    logits = test_pred_output.predictions
    if isinstance(logits, tuple):
        logits = logits[0]
    preds = np.argmax(logits, axis=-1)
    true_labels = np.array(tokenized_data["test"]["label"])
    exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)

    predictions_path = os.path.join(args.output_dir, "native_test_predictions.csv")
    out_df = raw_test_df.copy()
    out_df["predicted_label"] = [ID2LABEL[p] for p in preds]
    out_df["is_correct"] = (preds == true_labels)
    out_df["prob_entailment"] = probs[:, 0].round(4)
    out_df["prob_neutral"] = probs[:, 1].round(4)
    out_df["prob_contradiction"] = probs[:, 2].round(4)
    out_df.to_csv(predictions_path, index=False)
    print(f"Test predictions saved to: {predictions_path}")


if __name__ == "__main__":
    main()
