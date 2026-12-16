import ast
import json
import math
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASELINES = ROOT / "baselines"
RESULTS = ROOT / "reference_results"


class RepositoryContracts(unittest.TestCase):
    def test_selected_scripts_parse(self):
        scripts = [
            "finetune.py",
            "finetune_sentiment_group1_matched.py",
            "finetune_lid.py",
            "finetune_hate_speech_odia.py",
            "lid.py",
            "evaluate_native_annotations.py",
        ]
        for name in scripts:
            path = BASELINES / name
            self.assertTrue(path.is_file(), path)
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    def test_ner_label_contract(self):
        tree = ast.parse((BASELINES / "finetune.py").read_text(encoding="utf-8"))
        labels = None
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "NER_LABELS"
                for target in node.targets
            ):
                labels = ast.literal_eval(node.value)
        self.assertEqual(
            labels,
            ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"],
        )

    def test_reference_results_are_completed_and_finite(self):
        files = sorted(RESULTS.rglob("*.json"))
        self.assertGreaterEqual(len(files), 7)
        for path in files:
            record = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(record.get("status"), "completed", path)
            self._assert_finite_metrics(record, path)

    def _assert_finite_metrics(self, value, path, key=""):
        if isinstance(value, dict):
            for child_key, child in value.items():
                self._assert_finite_metrics(child, path, child_key)
        elif isinstance(value, list):
            for child in value:
                self._assert_finite_metrics(child, path, key)
        elif isinstance(value, float) and any(
            token in key.lower() for token in ("accuracy", "f1", "precision", "recall", "loss")
        ):
            self.assertTrue(math.isfinite(value), f"{path}: {key}={value}")

    def test_expected_held_out_sizes(self):
        expected = {
            "sentiment/sentiment.json": 152_116,
            "ner/ner.json": 994,
            "nli/xnli.json": 5_010,
            "romanized_lid/lid.json": 55_821,
            "hate_speech/hate_speech.json": 179,
        }
        for relative, rows in expected.items():
            record = json.loads((RESULTS / relative).read_text(encoding="utf-8"))
            if relative.startswith("sentiment/"):
                actual = record["evaluations"]["group1_held_out_test"]["rows"]
            elif relative.startswith("hate_speech/"):
                actual = record["held_out_external_test"]["rows"]
            else:
                actual = record["held_out_test"]["rows"]
            self.assertEqual(actual, rows, relative)


if __name__ == "__main__":
    unittest.main()
