"""Check expansion safety and exact preservation of held-out records."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import copy
import unittest

from prepare_dataset import record_id
from prepare_expanded_training import merge_training
from test_prepare_dataset import sample


class ExpandedTrainingTests(unittest.TestCase):
    def setUp(self):
        self.original = {
            "train": [sample("train0", 1, 1, 0), sample("train1", 1, 2, 1)],
            "validation": [sample("val0", 1, 3, 0), sample("val1", 1, 4, 1)],
            "test": [sample("test0", 1, 5, 0), sample("test1", 1, 6, 1)],
        }

    def test_only_train_grows_and_inputs_remain_unchanged(self):
        before = copy.deepcopy(self.original)
        new = sample("new", 1, 7, 0)
        result = merge_training(self.original, [new], {record_id(new)})
        self.assertEqual(len(result["train"]), 3)
        self.assertEqual(result["validation"], before["validation"])
        self.assertEqual(result["test"], before["test"])
        self.assertEqual(self.original, before)

    def test_heldout_content_is_rejected_with_a_new_id(self):
        new = sample("new", 1, 7, 0)
        new["prompt"] = self.original["test"][0]["prompt"]
        with self.assertRaisesRegex(ValueError, "held-out"):
            merge_training(self.original, [new], {record_id(new)})

    def test_heldout_layout_is_rejected_even_with_new_top_row(self):
        new = sample("new", 1, 5, 0)
        new["level"][0][0] = 8
        with self.assertRaisesRegex(ValueError, "held-out"):
            merge_training(self.original, [new], {record_id(new)})

    def test_opposite_label_for_existing_training_layout_is_rejected(self):
        new = sample("new", 1, 1, 1)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            merge_training(self.original, [new], {record_id(new)})


if __name__ == "__main__":
    unittest.main()
