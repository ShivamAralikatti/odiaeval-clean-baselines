import ast
import json
import math
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class SelectedPipelinesTest(unittest.TestCase):
    def test_every_objective_has_readme_and_three_stage_code(self):
        expected = {
            "sentiment": ["stage1_train.py", "stage2_evaluate_native.py", "stage3/train_native.py"],
            "ner": ["stage1/train.py", "stage2/evaluate_native.py", "stage3/train_native.py"],
            "nli": ["stage1/train.py", "stage2/evaluate_native.py", "stage3/train_native.py"],
        }
        for objective, files in expected.items():
            self.assertTrue((ROOT / objective / "README.md").is_file(), objective)
            for relative in files:
                self.assertTrue((ROOT / objective / relative).is_file(), f"{objective}/{relative}")

    def test_reviewed_results_are_present(self):
        expected = {
            "sentiment/results/README.md",
            "sentiment/results/stage1.json",
            "sentiment/results/stage1.txt",
            "ner/results/README.md",
            "ner/results/stage1.json",
            "nli/results/README.md",
            "nli/results/stage1.json",
        }
        for task in ("sentiment", "ner", "nli"):
            for stage in (2, 3):
                expected.add(f"{task}/results/stage{stage}.json")
        actual = {
            str(path.relative_to(ROOT))
            for path in ROOT.rglob("*")
            if path.is_file() and ".git" not in path.parts and "results" in path.parts
        }
        self.assertEqual(actual, expected)
        self.assertFalse((ROOT / "RESULTS.md").exists())
        self.assertFalse((ROOT / "results_summary.json").exists())

    def test_result_json_numbers_are_finite(self):
        def check(value, path):
            if isinstance(value, dict):
                for child in value.values():
                    check(child, path)
            elif isinstance(value, list):
                for child in value:
                    check(child, path)
            elif isinstance(value, float):
                self.assertTrue(math.isfinite(value), path)

        for path in ROOT.glob("*/results/*.json"):
            check(json.loads(path.read_text(encoding="utf-8")), path)

    def test_stage1_row_contracts(self):
        sentiment = json.loads((ROOT / "sentiment/results/stage1.json").read_text())
        self.assertEqual(
            {key: sentiment["rows"][key] for key in ("train", "validation", "test")},
            {"train": 1_216_925, "validation": 152_116, "test": 152_116},
        )
        ner = json.loads((ROOT / "ner/results/stage1.json").read_text())
        self.assertEqual(ner["rows"], {"train": 196_793, "validation": 993, "test": 994})
        nli = json.loads((ROOT / "nli/results/stage1.json").read_text())
        self.assertEqual(nli["rows"], {"train": 392_702, "validation": 2_490, "test": 5_010})

    def test_native_lock_and_comparison(self):
        import csv
        lock = json.loads((ROOT / "native/lock.json").read_text())
        with (ROOT / "native/comparison.csv").open() as f:
            rows = list(csv.reader(f))[1:]
        self.assertEqual(len(rows), 5)
        for task, metric, first, second, third, change, count in rows:
            a, b, c = [json.loads((ROOT / task / "results" / f"stage{i}.json").read_text())
                       for i in (1, 2, 3)]
            prefix = {"sentiment": "01", "ner": "02", "nli": "03"}[task]
            n = next(v["test"][0] for k, v in lock.items() if k.startswith(prefix))
            self.assertEqual((b["n"], c["n"], int(count)), (n, n, n))
            key = {"sentiment": "ensemble_" + metric, "ner": "test_f1",
                   "nli": "test_accuracy" if metric == "accuracy" else "test_f1_macro"}[task]
            score = a.get("metrics", a.get("test_metrics"))[key]
            self.assertEqual([float(x) for x in (first, second, third, change)],
                             [round(x * 100, 2) for x in (score, b[metric], c[metric], c[metric]-b[metric])])

    def test_python_sources_parse(self):
        for path in ROOT.rglob("*.py"):
            if ".git" in path.parts:
                continue
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


if __name__ == "__main__":
    unittest.main()
