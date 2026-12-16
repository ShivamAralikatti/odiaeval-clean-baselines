import ast
import json
import math
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class SelectedPipelinesTest(unittest.TestCase):
    def test_manifest_has_five_unique_selected_groups(self):
        manifest = json.loads((ROOT / "selection_manifest.json").read_text())
        objectives = manifest["objectives"]
        self.assertEqual(set(objectives), {"sentiment", "ner", "nli", "romanized_lid", "hate_speech"})
        self.assertEqual([objectives[name]["group"] for name in objectives], [1, 2, 3, 4, 6])
        for item in objectives.values():
            self.assertEqual(len(item["commit"]), 40)

    def test_every_objective_has_three_stage_code(self):
        expected = {
            "sentiment": ["stage1_train.py", "stage2_evaluate_native.py", "stage3/train_native.py"],
            "ner": ["stage1/train.py", "stage2/evaluate_native.py", "stage3/train_native.py"],
            "nli": ["stage1/train.py", "stage2/evaluate_native.py", "stage3/train_native.py"],
            "romanized_lid": ["stages_1_2/indiclid_pipeline.ipynb", "stage3/scripts/ftr_train.py", "stage3/scripts/bert_train.py"],
            "hate_speech": ["src/finetune.py", "src/native_eval.py", "src/nv3_task1_recipe.py"],
        }
        for objective, files in expected.items():
            for relative in files:
                self.assertTrue((ROOT / objective / relative).is_file(), f"{objective}/{relative}")

    def test_python_sources_parse(self):
        for path in ROOT.rglob("*.py"):
            if ".git" in path.parts:
                continue
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    def test_result_json_numbers_are_finite(self):
        files = list(ROOT.glob("*/results/*.json"))
        self.assertGreaterEqual(len(files), 12)

        def check(value, path):
            if isinstance(value, dict):
                for child in value.values():
                    check(child, path)
            elif isinstance(value, list):
                for child in value:
                    check(child, path)
            elif isinstance(value, float):
                self.assertTrue(math.isfinite(value), path)

        for path in files:
            check(json.loads(path.read_text(encoding="utf-8")), path)

    def test_summary_records_all_three_stages(self):
        summary = json.loads((ROOT / "results_summary.json").read_text())
        self.assertEqual(set(summary), {"sentiment", "ner", "nli", "romanized_lid", "hate_speech"})
        for objective, result in summary.items():
            self.assertTrue({"stage1", "stage2", "stage3"}.issubset(result), objective)
            self.assertGreater(result["stage1"]["test_rows"], 0)
            self.assertGreater(result["stage2"]["test_rows"], 0)
            self.assertGreater(result["stage3"]["test_rows"], 0)


if __name__ == "__main__":
    unittest.main()
