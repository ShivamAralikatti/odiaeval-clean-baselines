import ast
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

    def test_historical_results_are_absent(self):
        self.assertFalse((ROOT / "RESULTS.md").exists())
        self.assertFalse((ROOT / "results_summary.json").exists())
        committed = [
            path for path in ROOT.rglob("*")
            if path.is_file() and ".git" not in path.parts and "results" in path.parts
        ]
        self.assertEqual(committed, [])

    def test_python_sources_parse(self):
        for path in ROOT.rglob("*.py"):
            if ".git" in path.parts:
                continue
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


if __name__ == "__main__":
    unittest.main()
