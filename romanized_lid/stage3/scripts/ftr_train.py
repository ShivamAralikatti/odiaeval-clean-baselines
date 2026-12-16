"""Train the Task 3 FastText model with Group 4's Task 1 recipe.

Extracted from the submitted Task 1 notebook: balance the native training split,
train the IndicLID-FTR architecture for seeds 42/7/1, and select the seed using
validation macro-F1 only. The native test file is never opened here.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import balanced, load, metrics, patch_fasttext, split_train, write_ft


TRAIN = "data/native_train.jsonl"
TRAIN_FT = "out/native_train.ft"
MODEL_OUT = "out/models/indiclid_ftr_native.bin"
RESULT_OUT = "out/ftr_train.json"
SEEDS = (42, 7, 1)
LR_LADDER = (0.5, 0.3, 0.2, 0.1)


def train_candidate(fasttext, seed):
    last_error = None
    for learning_rate in LR_LADDER:
        try:
            model = fasttext.train_supervised(
                TRAIN_FT,
                dim=8,
                minn=3,
                maxn=6,
                wordNgrams=4,
                lr=learning_rate,
                epoch=30,
                loss="softmax",
                bucket=2_000_000,
                thread=1,
                seed=seed,
                verbose=0,
            )
            return model, learning_rate
        except RuntimeError as error:
            last_error = error
    raise last_error


def predict(model, texts):
    labels, _ = model.predict(texts)
    return [label[0].removeprefix("__label__") for label in labels]


def main():
    os.makedirs("out/models", exist_ok=True)
    fasttext = patch_fasttext()
    train, validation = split_train(load(TRAIN))
    balanced_train = balanced(train)
    write_ft(balanced_train, TRAIN_FT)
    texts = [row["norm"] for row in validation]
    gold = [row["quality"] for row in validation]

    candidates = []
    for seed in SEEDS:
        model, learning_rate = train_candidate(fasttext, seed)
        predictions = predict(model, texts)
        score = metrics(gold, predictions)
        candidates.append((score["macro_f1"], seed, learning_rate, model, predictions, score))
        print(f"seed={seed} lr={learning_rate} validation macro-F1={score['macro_f1']:.2f}")

    candidates.sort(key=lambda item: (-item[0], SEEDS.index(item[1])))
    _, seed, learning_rate, model, predictions, score = candidates[0]
    model.save_model(MODEL_OUT)
    result = {
        "recipe": "Group 4 Task 1 FastText recipe applied to Native Odia training data",
        "training": {
            "rows_before_balancing": len(train),
            "rows_after_balancing": len(balanced_train),
            "validation_rows": len(validation),
            "seeds": list(SEEDS),
            "selected_seed": seed,
            "learning_rate": learning_rate,
            "epochs": 30,
            "dim": 8,
            "minn": 3,
            "maxn": 6,
            "wordNgrams": 4,
            "bucket": 2_000_000,
            "loss": "softmax",
        },
        "validation": score,
        "validation_predictions_selected": dict(zip([row["id"] for row in validation], predictions)),
    }
    with open(RESULT_OUT, "w", encoding="utf-8") as destination:
        json.dump(result, destination, indent=2, ensure_ascii=False)
    print(f"selected seed={seed}; wrote {MODEL_OUT} and {RESULT_OUT}")


if __name__ == "__main__":
    main()
