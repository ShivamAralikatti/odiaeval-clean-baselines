import torch, json, sys, hashlib
from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification as C,
    AutoModelForTokenClassification as T,
)
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from seqeval.metrics import f1_score as entity_f1

sys.path.insert(0, "../ner/stage2")
from evaluate_native import load_native, predict

manifest = json.load(open("lock.json"))
result = {}
for i, name in enumerate(["sentiment", "nli", "ner"]):
    p = next(Path("test").glob(["01", "03", "02"][i] + "*"))
    assert hashlib.sha256(p.read_bytes()).hexdigest() == manifest[p.name]["test"][1]
    a = list(map(json.loads, p.open()))
    paths = [
        ["sentiment42/final", "sentiment43/final"],
        ["nli42/final"],
        ["ner42/final"],
    ][i]
    for path in paths:
        record = json.load(open(path.split("/")[0] + ".json"))
        assert set(record["train"]).isdisjoint(record["valid"])
        assert set(record["train"] + record["valid"]).isdisjoint(x["id"] for x in a)
        assert record["steps"] == [130, 39, 660][i]
    probs = []
    for model in paths:
        tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
        m = (T if i == 2 else C).from_pretrained(model, local_files_only=True).eval()
        if i == 2:
            b, stats = load_native(p)
            y = [r["ner"] for r in b]
            pred = predict(m, tok, [r["words"] for r in b], "cpu")
            result[name] = dict(entity_f1=entity_f1(y, pred), stats=stats)
        else:
            labels = [
                ["negative", "positive"],
                ["entailment", "neutral", "contradiction"],
            ][i]
            y = [r["label"] for r in a]
            with torch.inference_mode():
                batches = []
                for j in range(0, len(a), 16):
                    b = a[j : j + 16]
                    inputs = (
                        [[x["text"] for x in b]]
                        if not i
                        else [[x[k] for x in b] for k in ["premise", "hypothesis"]]
                    )
                    enc = tok(
                        *inputs,
                        padding=True,
                        truncation=True,
                        max_length=[128, 256][i],
                        return_tensors="pt"
                    )
                    batches.append(m(**enc).logits.softmax(-1))
                probs.append(torch.cat(batches))
        del m
    if i != 2:
        pred = [labels[j] for j in torch.stack(probs).mean(0).argmax(-1).tolist()]
        result[name] = dict(
            accuracy=accuracy_score(y, pred),
            macro_f1=f1_score(y, pred, average="macro"),
            labels=labels,
            confusion=confusion_matrix(y, pred, labels=labels).tolist(),
        )
    assert len(pred) == len(y) == len(a)
    result[name].update(n=len(a), models=paths)
    print(name, result[name], flush=True)
    with open(name + ".jsonl", "w") as h:
        for x, g, q in zip(a, y, pred):
            print(json.dumps(dict(id=x["id"], gold=g, prediction=q)), file=h)
Path("metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False))
