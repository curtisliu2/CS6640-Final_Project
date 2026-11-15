"""Check the tile/channel convention and a finite MLP backward pass."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch
import torch
from train_mlp import encode_tiles, make_model, run_training
from test_prepare_dataset import sample
from tune_mlp import candidate_grid, validation_key


class MLPTests(unittest.TestCase):
    def test_encoding_and_gradient_step(self):
        level = [[0] * 16 for _ in range(16)]
        level[2][3] = 12
        inputs, labels = encode_tiles([{"level": level, "playable": 0},
                                       {"level": [[8] * 16 for _ in range(16)], "playable": 1}])
        self.assertEqual(tuple(inputs.shape), (2, 13, 16, 16))
        self.assertEqual(inputs[0, 12, 2, 3].item(), 1)
        self.assertEqual(inputs[0, 0, 2, 3].item(), 0)
        self.assertTrue(torch.all(inputs.sum(dim=1) == 1))
        model = make_model()
        logits = model(inputs).squeeze(1)
        loss = torch.nn.BCEWithLogitsLoss()(logits, labels)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_smaller_models_have_the_expected_parameter_counts(self):
        self.assertEqual(sum(p.numel() for p in make_model((64, 16)).parameters()), 214113)
        self.assertEqual(sum(p.numel() for p in make_model((128, 32)).parameters()), 430273)
        self.assertEqual(sum(p.numel() for p in make_model().parameters()), 868737)

    def test_validation_only_does_not_touch_test_rows(self):
        splits = {"train": [sample("a", 1, 1, 0), sample("b", 1, 2, 1)],
                  "validation": [sample("c", 1, 3, 0), sample("d", 1, 4, 1)],
                  # This deliberately cannot be encoded or evaluated.
                  "test": [{"poison": "No level or label may be read during tuning"}]}
        manifest = {"source_sha256": "fixture", "cleaned_sha256": "fixture", "splits_sha256": "fixture"}
        with TemporaryDirectory() as temp, patch("train_mlp.load_prepared", return_value=(splits, manifest)), patch("train_mlp.save_figures"):
            result = run_training(Path(temp), Path(temp) / "run", epochs=1, patience=1,
                                  device="cpu", hidden_sizes=(4, 2), dropout=0,
                                  evaluate_test=False)
            self.assertNotIn("test", result)
            self.assertFalse(result["test_evaluated"])
            self.assertFalse((Path(temp) / "run/test_predictions.csv").exists())

    def test_selection_ignores_test_values(self):
        weaker = {"validation_balanced_accuracy": 0.60, "validation_unplayable_f1": 0.5,
                  "parameters": 1, "test_balanced_accuracy": 1.0}
        stronger = {"validation_balanced_accuracy": 0.70, "validation_unplayable_f1": 0.4,
                    "parameters": 2, "test_balanced_accuracy": 0.0}
        self.assertIs(min([weaker, stronger], key=validation_key), stronger)
        grid = candidate_grid()
        self.assertEqual(len(grid), 12)
        self.assertEqual(len({(tuple(c['hidden_sizes']), c['learning_rate'], c['dropout'], c['weight_decay']) for c in grid}), 12)


if __name__ == "__main__":
    unittest.main()
