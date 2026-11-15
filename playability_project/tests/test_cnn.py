"""Check spatial shapes, CNN gradients, and the shared test-set guard."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from train_cnn import make_cnn, ARCHITECTURE
from train_mlp import encode_tiles, run_training
from test_prepare_dataset import sample


class CNNTests(unittest.TestCase):
    def test_spatial_shapes_and_parameter_count(self):
        model = make_cnn()
        inputs, _ = encode_tiles([sample("a", 1, 1, 0), sample("b", 1, 2, 1)])
        self.assertEqual(tuple(model[:6](inputs).shape), (2, 64, 4, 4))
        self.assertEqual(tuple(model(inputs).shape), (2, 1))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 87937)

    def test_finite_backward_pass(self):
        model = make_cnn()
        inputs, labels = encode_tiles([sample("a", 1, 1, 0), sample("b", 1, 2, 1)])
        loss = torch.nn.BCEWithLogitsLoss()(model(inputs).squeeze(1), labels)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_factory_uses_shared_validation_only_guard(self):
        splits = {"train": [sample("a", 1, 1, 0), sample("b", 1, 2, 1)],
                  "validation": [sample("c", 1, 3, 0), sample("d", 1, 4, 1)],
                  "test": [{"poison": "Must not be encoded during validation-only training"}]}
        manifest = {"source_sha256": "fixture", "cleaned_sha256": "fixture", "splits_sha256": "fixture"}
        with TemporaryDirectory() as temp, patch("train_mlp.load_prepared", return_value=(splits, manifest)), patch("train_mlp.save_figures"):
            result = run_training(Path(temp), Path(temp) / "run", epochs=1, patience=1,
                                  device="cpu", model_factory=make_cnn, architecture=ARCHITECTURE,
                                  model_metadata={"kind": "cnn", "name": "Tile CNN"}, evaluate_test=False)
            self.assertIsNone(result["config"]["hidden_sizes"])
            self.assertEqual(result["config"]["model_metadata"]["kind"], "cnn")
            self.assertNotIn("test", result)
            self.assertFalse((Path(temp) / "run/test_predictions.csv").exists())


if __name__ == "__main__":
    unittest.main()
