"""Check generation-draw weighting, text isolation, and frozen-feature pooling."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import unittest
import torch
from train_prompt import group_draws, audit_splits, pool_embeddings, draw_weighted_loss, make_prompt_model


def row(prompt_id, seed, label=1, prompt="one pipe."):
    return {"prompt_id": prompt_id, "seed": seed, "prompt": prompt,
            "playable": label, "layout_sha256": str(label)}


class PromptTests(unittest.TestCase):
    def test_duplicate_aliases_do_not_overweight_draws(self):
        groups = group_draws([row("a", 1), row("b", 1), row("a", 2, 0), row("a", 3)])
        self.assertEqual(groups[0]["draws"], 3)
        self.assertAlmostEqual(groups[0]["playable_rate"], 2 / 3)
        self.assertEqual(groups[0]["draw_record_ids"][0], ["a:1", "b:1"])

    def test_conflicting_repeat_is_rejected(self):
        with self.assertRaises(ValueError):
            group_draws([row("a", 1), row("b", 1, 0)])

    def test_text_overlap_is_rejected(self):
        with self.assertRaises(ValueError):
            audit_splits({"train": [row("a", 1)], "test": [row("b", 2)]})

    def test_aggregate_bce_equals_binary_draw_bce(self):
        logits = torch.tensor([0.3, -0.8], requires_grad=True)
        aggregate = draw_weighted_loss(logits, torch.tensor([2 / 3, 0.5]), torch.tensor([3., 2.]))
        expanded = torch.nn.functional.binary_cross_entropy_with_logits(
            logits[[0, 0, 0, 1, 1]], torch.tensor([1., 1., 0., 1., 0.]))
        self.assertTrue(torch.allclose(aggregate, expanded))
        self.assertTrue(torch.allclose(torch.autograd.grad(aggregate, logits)[0], torch.autograd.grad(expanded, logits)[0]))

    def test_pooling_excludes_padding_outputs(self):
        result = pool_embeddings(torch.tensor([[[3., 4.], [999., 999.]]]), torch.tensor([[1, 0]]), 0)
        self.assertTrue(torch.allclose(result, torch.tensor([[0.6, 0.8]])))
        with self.assertRaises(ValueError):
            pool_embeddings(torch.ones(1, 2, 2), torch.zeros(1, 2, dtype=torch.long), 0)

    def test_head_shape_and_backward(self):
        model = make_prompt_model()
        logits = model(torch.randn(3, 128)).squeeze(1)
        loss = draw_weighted_loss(logits, torch.tensor([0., 0.5, 1.]), torch.tensor([10., 10., 10.]))
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 9313)


if __name__ == "__main__":
    unittest.main()
