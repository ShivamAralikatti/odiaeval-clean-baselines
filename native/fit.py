import torch, sys, json, hashlib, html, re, os
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from seqeval.metrics import f1_score as entity
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification as C,
    AutoModelForTokenClassification as T,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
    DataCollatorForTokenClassification,
    set_seed,
    EarlyStoppingCallback,
)
import numpy as np

sys.path.insert(0, "../ner/stage2")
from evaluate_native import load_native

base = "ai4bharat/IndicBERTv2-MLM-only"
rev = "8598f13fe52443bc3fc054fcd665944560145b5c"
tok = AutoTokenizer.from_pretrained(base, revision=rev)
manifest = json.load(open("lock.json"))
for task in sys.argv[1:]:
    ner = task == "ner"
    sent = task == "sentiment"
    p = next(
        Path("train_pool").glob(dict(sentiment="01", ner="02", nli="03")[task] + "*")
    )
    assert (
        hashlib.sha256(p.read_bytes()).hexdigest() == manifest[p.name]["train_pool"][1]
    )
    a = list(map(json.loads, p.open()))
    labels = dict(
        sentiment=["negative", "positive"],
        nli=["entailment", "neutral", "contradiction"],
        ner=["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"],
    )[task]
    if sent:

        def keep(t):
            n = sum(c.isalpha() for c in t)
            return n and len(re.findall(r"[\u0B00-\u0B7F]", t)) / n > 0.3

        a = [x for x in a if keep(x["text"])]
        for x in a:
            x["text"] = " ".join(
                re.sub(
                    r"\bQuot\b",
                    '"',
                    re.sub(r"\bamp\b", "&", html.unescape(x["text"])),
                    flags=re.I,
                ).split()
            )
    if ner:
        b, stats = load_native(p)
        for x, r in zip(a, b):
            x.update(r)
    if task == "nli":
        keys = list(dict.fromkeys(x["premise"] for x in a))
        t, v = train_test_split(keys, test_size=0.2, random_state=42)
        train, val = ([x for x in a if x["premise"] in k] for k in [t, v])
    else:
        train, val = train_test_split(
            a,
            test_size=0.1,
            random_state=42,
            stratify=[
                any(t != "O" for t in x["ner"]) if ner else x["label"] for x in a
            ],
        )
    assert not {x.get("premise", x.get("text")) for x in train} & {
        x.get("premise", x.get("text")) for x in val
    }

    def encode(x):
        if ner:
            z = tok(
                x["words"], is_split_into_words=True, truncation=True, max_length=128
            )
            ids = z.word_ids()
            z["labels"] = [
                (
                    -100
                    if w is None or (j and w == ids[j - 1])
                    else labels.index(x["ner"][w])
                )
                for j, w in enumerate(ids)
            ]
        else:
            z = tok(
                *([x["text"]] if sent else [x["premise"], x["hypothesis"]]),
                truncation=True,
                max_length=128 if sent else 256
            )
            z["labels"] = labels.index(x["label"])
        return dict(z)

    def metrics(ev):
        q = ev.predictions.argmax(-1)
        g = ev.label_ids
        if not ner:
            return {"f1_macro": f1_score(g, q, average="macro")}

        def decode(arr):
            return [
                [labels[k] for k, y in zip(row, ref) if y != -100]
                for row, ref in zip(arr, g)
            ]

        return {"f1": entity(decode(g), decode(q), zero_division=0)}

    tr = list(map(encode, train))
    va = list(map(encode, val))
    for seed in [42, 43] if sent else [42]:
        set_seed(seed)
        name = task + str(seed)
        print(name, len(tr), len(va), flush=True)
        config = dict(
            output_dir=name + "/ckpt",
            learning_rate=3e-5 if sent else 2e-5,
            num_train_epochs=5 if sent else 10 if ner else 3,
            per_device_train_batch_size=32 if sent or ner else 64,
            per_device_eval_batch_size=64,
            seed=seed,
            fp16=sent or ner,
            report_to="none",
            save_total_limit=1 if ner else 2,
            load_best_model_at_end=True,
            metric_for_best_model="f1" if ner else "f1_macro",
            eval_strategy="epoch" if ner else "steps",
            save_strategy="epoch" if ner else "steps",
            logging_steps=10,
            disable_tqdm=True,
        )
        if not ner:
            config.update(
                eval_steps=500,
                save_steps=500,
                weight_decay=0.01,
                warmup_steps=0.1 if sent else 100,
            )
        if task == "nli":
            config.update(
                bf16=True, tf32=True, dataloader_num_workers=8, save_only_model=True
            )
        args = TrainingArguments(**config)
        model = (T if ner else C).from_pretrained(
            base,
            revision=rev,
            num_labels=len(labels),
            id2label=dict(enumerate(labels)),
            label2id={k: i for i, k in enumerate(labels)},
        )
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=tr,
            eval_dataset=va,
            processing_class=tok,
            data_collator=(
                DataCollatorForTokenClassification if ner else DataCollatorWithPadding
            )(tok),
            compute_metrics=metrics,
            callbacks=(
                [EarlyStoppingCallback(early_stopping_patience=5)] if sent else []
            ),
        )
        trainer.train()
        score = trainer.evaluate()
        trainer.save_model(name + "/final")
        tok.save_pretrained(name + "/final")
        record = dict(
            config=config,
            model=base,
            revision=rev,
            steps=trainer.state.global_step,
            best=trainer.state.best_model_checkpoint,
            validation=score,
            train=[r["id"] for r in train],
            valid=[r["id"] for r in val],
        )
        Path(name + ".json").write_text(json.dumps(record, allow_nan=False))
        print("DONE", name, score)
        del trainer, model
        torch.cuda.empty_cache()
