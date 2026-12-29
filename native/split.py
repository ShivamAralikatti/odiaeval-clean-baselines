from pathlib import Path
import json, random, hashlib, unicodedata, collections, zipfile
import sys

root = Path.cwd()
manifest = {}
for task, nt in [("01", 234), ("02", 586), ("03", 255)]:
    f = next((Path(sys.argv[1])).glob(task + "*jsonl"))
    old = list(map(json.loads, (Path(sys.argv[2]) / f.name).open()))
    train = list(map(json.loads, f.open()))
    rng = random.Random(42)

    def norm(t):
        return " ".join(unicodedata.normalize("NFC", t).split())

    def key(x):
        return norm(x.get("premise", x.get("text")))

    assert len(set(x["id"] for x in old + train)) == len(old + train)
    assert not set(map(key, old)) & set(map(key, train))
    if task == "01":
        assert {x["label"] for x in old + train} == {"positive", "negative"}
        sel = rng.sample(
            [x for x in old if x["label"] == "positive"], 127
        ) + rng.sample([x for x in old if x["label"] == "negative"], 107)
    elif task == "02":
        sel = old + rng.sample(train, 136)
    else:
        assert len(set(map(key, old + train))) == 427
        for b in (old, train):
            assert set(collections.Counter(map(key, b)).values()) == {3}
        keys = set(rng.sample(sorted(set(map(key, old))), 85))
        sel = [x for x in old if key(x) in keys]
    assert len(sel) == nt
    rng.shuffle(sel)
    keys = set(map(key, sel))
    parts = {
        "test": sel,
        "train_pool": [x for x in train if key(x) not in keys],
        "quarantine": [x for x in old if key(x) not in keys],
    }
    assert sum(map(len, parts.values())) == len(old + train)
    manifest[f.name] = {}
    for part, rows in parts.items():
        p = root / part / f.name
        p.parent.mkdir(exist_ok=True)
        p.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
        manifest[f.name][part] = [len(rows), hashlib.sha256(p.read_bytes()).hexdigest()]
(root / "lock.json").write_text(json.dumps(manifest, indent=2))
print(manifest)
