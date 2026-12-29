from pathlib import Path
import json, hashlib
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from seqeval.metrics import f1_score as entity
from collections import Counter

for folder in (Path("../work-stage2"), Path(".")):
    m = json.load((folder / "metrics.json").open())
    for num, t in enumerate(["sentiment", "ner", "nli"], 1):
        p = next(Path("test").glob("0" + str(num) + "*"))
        b = list(map(json.loads, p.open()))
        x = list(map(json.loads, (folder / (t + ".jsonl")).open()))
        assert [r["id"] for r in x] == [r["id"] for r in b]
        assert len(b) == m[t]["n"]
        y = [r["gold"] for r in x]
        q = [r["prediction"] for r in x]
        if t == "ner":
            assert all(len(g) == len(pred) for g, pred in zip(y, q))
            assert abs(entity(y, q) - m[t]["entity_f1"]) < 1e-10
            print(t, Counter(k for r in q for k in r if k.startswith("B-")))
        else:
            assert y == [r["label"] for r in b]
            assert abs(f1_score(y, q, average="macro") - m[t]["macro_f1"]) < 1e-10
            assert accuracy_score(y, q) == m[t]["accuracy"]
            assert (
                confusion_matrix(y, q, labels=m[t]["labels"]).tolist()
                == m[t]["confusion"]
            )
            print(t, Counter(q))
        if folder == Path("."):
            assert y == [
                r["gold"]
                for r in map(
                    json.loads, (Path("../work-stage2") / (t + ".jsonl")).open()
                )
            ]
            for seed in [42, 43] if num == 1 else [42]:
                s = json.load(open(t + str(seed) + ".json"))
                assert set(s["train"] + s["valid"]) <= {
                    r["id"]
                    for r in map(json.loads, (Path("train_pool") / p.name).open())
                }
                print(t, seed, s["steps"], len(s["train"]), len(s["valid"]), s["best"])
print("Verified splits, predictions and metrics")
