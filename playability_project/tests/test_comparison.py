"""Reject comparisons that mix scenes, labels, layouts, or thresholds."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import unittest
from compare_models import validate_predictions


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.reference = {"record_id": "a:1", "prompt_id": "a", "seed": 1,
                          "layout_sha256": "layout", "true_label": 0}
        self.prediction = {**self.reference, "playable_score": 0.3, "predicted_label": 0}

    def test_matching_prediction(self):
        validate_predictions([self.prediction], [self.reference])

    def test_count_and_cohort_mismatches(self):
        with self.assertRaises(ValueError):
            validate_predictions([], [self.reference])
        for key in self.reference:
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_predictions([{**self.prediction, key: "different"}], [self.reference])

    def test_invalid_score_and_threshold(self):
        for score in (float("nan"), float("inf"), -0.1, 1.1, 0.8):
            with self.subTest(score=score), self.assertRaises(ValueError):
                validate_predictions([{**self.prediction, "playable_score": score}], [self.reference])


if __name__ == "__main__":
    unittest.main()
