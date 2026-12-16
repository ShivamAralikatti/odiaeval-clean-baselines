"""Train the Task 3 BERT component with Group 4's Task 1 recipe.

The published IndicLID-BERT supplies the initial 22-label weights. Only the last
encoder layer, pooler, and classifier are trained for one epoch on the balanced
Native Odia training split. Selection and test evaluation happen in later scripts.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BERT_IDX, balanced, bert_predict, build_bert, load, metrics, split_train


SEED = 42
MAX_LENGTH = 128
BATCH_SIZE = 32
LEARNING_RATE = 2e-5
EPOCHS = 1


class NativeDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return row["norm"], BERT_IDX[row["label"]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--published_bert", default="models/indiclid-bert.pt")
    parser.add_argument("--train", default="data/native_train.jsonl")
    parser.add_argument("--out_model", default="out/models/indiclid_bert_native.pt")
    parser.add_argument("--out_json", default="out/bert_train.json")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained("ai4bharat/IndicBERTv2-MLM-only")

    # The official release is a legacy Python pickle. Use only the trusted AI4Bharat file.
    published = torch.load(args.published_bert, map_location="cpu", weights_only=False)
    model = build_bert(published.state_dict()).to(device)
    del published

    for parameter in model.parameters():
        parameter.requires_grad = False
    for module in (model.bert.encoder.layer[-1], model.bert.pooler, model.classifier):
        for parameter in module.parameters():
            parameter.requires_grad = True

    train, validation = split_train(load(args.train))
    train = balanced(train)

    def collate(batch):
        texts, labels = zip(*batch)
        encoded = tokenizer(
            list(texts), return_tensors="pt", padding=True, truncation=True, max_length=MAX_LENGTH
        )
        return encoded, torch.tensor(labels)

    generator = torch.Generator().manual_seed(SEED)
    loader = DataLoader(
        NativeDataset(train), batch_size=BATCH_SIZE, shuffle=True, generator=generator, collate_fn=collate
    )
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad], lr=LEARNING_RATE
    )
    loss_function = torch.nn.CrossEntropyLoss()

    model.train()
    running_loss = 0.0
    for encoded, labels in loader:
        encoded = {name: value.to(device) for name, value in encoded.items()}
        labels = labels.to(device)
        logits = model(input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"]).logits
        loss = loss_function(logits, labels)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        running_loss += loss.item()

    validation_texts = [row["norm"] for row in validation]
    predictions = bert_predict(model.cpu(), tokenizer, validation_texts, max_length=MAX_LENGTH)
    score = metrics([row["quality"] for row in validation], predictions)
    os.makedirs(os.path.dirname(args.out_model), exist_ok=True)
    torch.save(model.state_dict(), args.out_model)
    result = {
        "recipe": "Group 4 Task 1 BERT recipe applied to Native Odia training data",
        "training": {
            "rows_after_balancing": len(train),
            "validation_rows": len(validation),
            "seed": SEED,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "max_length": MAX_LENGTH,
            "train_loss": running_loss / len(loader),
            "trainable": "last encoder layer + pooler + classifier",
        },
        "validation": score,
        "validation_predictions": dict(zip([row["id"] for row in validation], predictions)),
    }
    with open(args.out_json, "w", encoding="utf-8") as destination:
        json.dump(result, destination, indent=2, ensure_ascii=False)
    print(f"wrote {args.out_model} and {args.out_json}")


if __name__ == "__main__":
    main()
