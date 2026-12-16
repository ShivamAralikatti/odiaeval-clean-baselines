#!/usr/bin/env python3
"""
Odia IndicXNLI Fine-tuning with IndicBERTv2
Supports both trial mode (for quick verification) and full training.
Usage:
    # Quick trial run (10 steps with validation evaluation at step 5):
    python train.py --trial

    # Full training (3 epochs):
    python train.py
"""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer
)
import evaluate


def parse_args():
    parser = argparse.ArgumentParser(description="IndicBERTv2 Odia IndicXNLI Trainer")
    parser.add_argument("--trial", action="store_true", help="Run a quick 10-step trial with evaluation")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs for full run")
    parser.add_argument("--batch_size", type=int, default=64, help="Per-device train batch size (default 64 for ~30-35GB on RTX 6000 Ada)")
    parser.add_argument("--eval_batch_size", type=int, default=64, help="Per-device eval batch size")
    parser.add_argument("--grad_accum", type=int, default=1, help="Gradient accumulation steps (default 1)")
    parser.add_argument("--num_workers", type=int, default=8, help="Dataloader CPU worker processes for prefetching")
    parser.add_argument("--learning_rate", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--output_dir", type=str, default="./results/indicbertv2_odia", help="Output directory")
    parser.add_argument("--result_file", type=str, default="./results/stage1.json", help="Machine-readable result JSON")
    return parser.parse_args()


def main():
    args = parse_args()
    print("=" * 60)
    print("Odia IndicXNLI Fine-tuning (IndicBERTv2)")
    print(f"Mode: {'TRIAL (10 steps)' if args.trial else f'FULL TRAINING ({args.epochs} epochs)'}")
    print("=" * 60)

    # 1. CHECK GPU
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"GPU memory: {round(gpu_mem, 2)} GB")

    # 2. LOAD DATASET
    print("\nLoading Odia IndicXNLI dataset...")
    dataset = load_dataset(
        "parquet",
        data_files={
            "train": "https://huggingface.co/datasets/Divyanshu/indicxnli/resolve/refs%2Fconvert%2Fparquet/or/train/0000.parquet",
            "validation": "https://huggingface.co/datasets/Divyanshu/indicxnli/resolve/refs%2Fconvert%2Fparquet/or/validation/0000.parquet",
            "test": "https://huggingface.co/datasets/Divyanshu/indicxnli/resolve/refs%2Fconvert%2Fparquet/or/test/0000.parquet"
        }
    )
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

    # 6. TRAINING CONFIGURATION
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        max_steps=10 if args.trial else -1,
        num_train_epochs=1 if args.trial else args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        warmup_steps=100,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported() and torch.cuda.is_available(),
        tf32=True,
        dataloader_num_workers=args.num_workers,
        dataloader_pin_memory=True,
        eval_strategy="steps",
        eval_steps=5 if args.trial else 500,
        save_strategy="steps",
        save_steps=5 if args.trial else 500,
        save_total_limit=2,
        save_only_model=True,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        logging_steps=1 if args.trial else 50,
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
    print("TEST RESULTS")
    print("=" * 60)
    test_res = trainer.evaluate(tokenized_data["test"], metric_key_prefix="test")
    print(test_res)

    # 9. SAVE FINAL MODEL
    final_model_path = f"{args.output_dir}/final_model"
    trainer.save_model(final_model_path)
    tokenizer.save_pretrained(final_model_path)
    print(f"\nFinal model saved to: {final_model_path}")

    result = {
        "status": "completed",
        "task": "nli",
        "stage": 1,
        "model": MODEL_NAME,
        "dataset": "Divyanshu/indicxnli (Odia parquet conversion)",
        "rows": {name: len(dataset[name]) for name in ("train", "validation", "test")},
        "settings": {
            "epochs": 1 if args.trial else args.epochs,
            "learning_rate": args.learning_rate,
            "train_batch_size": args.batch_size,
            "eval_batch_size": args.eval_batch_size,
            "gradient_accumulation_steps": args.grad_accum,
            "max_length": 256,
            "warmup_steps": 100,
            "weight_decay": 0.01,
        },
        "validation_metrics": val_res,
        "test_metrics": test_res,
    }
    result_path = Path(args.result_file)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Result JSON saved to: {result_path}")


if __name__ == "__main__":
    main()
