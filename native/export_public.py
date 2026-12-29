"""Export only the approved training and locked test fields, never quarantine."""
import hashlib
import json
import sys
from pathlib import Path

root = Path(__file__).parent
fields = {
    "01": ("id", "text", "label"),
    "02": ("id", "text", "source", "entities"),
    "03": ("id", "premise", "hypothesis", "label"),
}


def export(source):
    manifest = {}
    for name, contract in json.loads((root / "lock.json").read_text()).items():
        manifest[name] = {}
        seen = set()
        for part in ("train_pool", "test"):
            raw = (source / part / name).read_bytes()
            rows = list(map(json.loads, raw.splitlines()))
            if [len(rows), hashlib.sha256(raw).hexdigest()] != contract[part]:
                raise ValueError(f"Original split mismatch: {part}/{name}")
            dest = root / "data" / part / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            with dest.open("w", encoding="utf-8", newline="\n") as out:
                for row in rows:
                    public = {k: row[k] for k in fields[name[:2]]}
                    if "premise" in public:
                        public["id"] = hashlib.sha256(row["id"].encode()).hexdigest()
                    if public["id"] in seen:
                        raise ValueError("Repeated ID")
                    seen.add(public["id"])
                    print(json.dumps(public, ensure_ascii=False), file=out)
            manifest[name][part] = [len(rows), hashlib.sha256(dest.read_bytes()).hexdigest()]
    (root / "data/lock.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    export(Path(sys.argv[1]))
