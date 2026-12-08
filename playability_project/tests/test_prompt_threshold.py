"""Check that current prompt decisions use 0.836 without changing tile defaults."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import numpy as np
from train_prompt import PROMPT_THRESHOLD, probability_metrics
from train_mlp import classification_metrics, write_predictions
from compare_models import validate_predictions


class PromptThresholdTests(unittest.TestCase):
    def test_current_prompt_decision_differs_from_tile_default(self):
        self.assertEqual(PROMPT_THRESHOLD, 0.836)
        rows = [{"prompt": "one pipe.", "playable": 0}, {"prompt": "one enemy.", "playable": 1}]
        scores = np.array([0.75, 0.90])
        prompt = probability_metrics(rows, scores)["classification"]
        tile_default = classification_metrics([0, 1], scores)
        self.assertEqual(prompt["accuracy"], 1)
        self.assertEqual(prompt["unplayable"]["recall"], 1)
        self.assertEqual(tile_default["unplayable"]["recall"], 0)

    def test_export_and_validator_respect_model_threshold(self):
        rows = [{"prompt_id": "a", "seed": 1, "layout_sha256": "grid", "playable": 0},
                {"prompt_id": "b", "seed": 1, "layout_sha256": "grid2", "playable": 1}]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "predictions.csv"
            write_predictions(path, rows, [PROMPT_THRESHOLD - 0.001, PROMPT_THRESHOLD], threshold=PROMPT_THRESHOLD)
            with path.open() as handle:
                exported = list(csv.DictReader(handle))
        self.assertEqual([r["predicted_label"] for r in exported], ["0", "1"])
        reference = [{k:v for k,v in r.items() if k not in ["playable_score", "predicted_label"]} for r in exported]
        validate_predictions(exported, reference, threshold=PROMPT_THRESHOLD)
        with self.assertRaises(ValueError):
            validate_predictions(exported, reference)


if __name__ == "__main__":
    unittest.main()
