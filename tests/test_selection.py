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
            "romanized_lid": ["stage1/run.py", "stages_1_2/indiclid_pipeline.ipynb", "stage3/scripts/ftr_train.py", "stage3/scripts/bert_train.py"],
            "hate_speech": ["src/build_dataset.py", "src/finetune.py", "src/native_eval.py", "src/nv3_task1_recipe.py"],
        }
        for objective, files in expected.items():
            self.assertTrue((ROOT / objective / "README.md").is_file(), objective)
            for relative in files:
                self.assertTrue((ROOT / objective / relative).is_file(), f"{objective}/{relative}")

    def test_only_fresh_stage1_results_are_present(self):
        expected = {
            "sentiment/results/README.md",
            "sentiment/results/stage1.json",
            "sentiment/results/stage1.txt",
            "ner/results/README.md",
            "ner/results/stage1.json",
            "nli/results/README.md",
            "nli/results/stage1.json",
            "romanized_lid/results/README.md",
            "romanized_lid/results/stage1.json",
            "hate_speech/results/README.md",
            "hate_speech/results/stage1.json",
            "hate_speech/results/stage1_dataset_stats.json",
        }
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
        lid = json.loads((ROOT / "romanized_lid/results/stage1.json").read_text())
        self.assertEqual(lid["rows"], {"train": 44_649, "valid": 5_581, "test": 5_591})
        self.assertEqual(lid["odia_rows"], {"train": 409, "valid": 51, "test": 52})
        hate = json.loads((ROOT / "hate_speech/results/stage1_dataset_stats.json").read_text())
        self.assertEqual(
            hate["stage67"]["splits"],
            {"train": 30_371, "validation": 3_744, "test": 3_739},
        )

    def test_python_sources_parse(self):
        for path in ROOT.rglob("*.py"):
            if ".git" in path.parts:
                continue
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


if __name__ == "__main__":
    unittest.main()
