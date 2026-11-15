"""Check that expansion screening uses agent rows, not just full-grid hashes."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from contextlib import redirect_stdout
import io
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evaluate_expansion import evaluate
from prepare_dataset import file_hash, layout_key
from test_prepare_dataset import sample
import hashlib


class ExpansionEvaluationTests(unittest.TestCase):
    def test_different_top_rows_still_form_an_ambiguous_evaluated_layout(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source.jsonl"
            rows = [sample(pid, seed, index * 10 + seed, seed % 2)
                    for index, pid in enumerate(("a", "b")) for seed in range(1, 11)]
            rows[0] = sample("a", 1, 50, 0)
            rows[10] = sample("b", 1, 50, 1)
            rows[10]["level"][0][0] = 8
            rows[10]["layout_sha256"] = hashlib.sha256(json.dumps(rows[10]["level"], separators=(",", ":")).encode()).hexdigest()
            settings = {"model_path": "fixture", "steps": 30, "guidance_scale": 7.5,
                        "caption_method": "regular", "device": "cpu"}
            for row in rows:
                row.update(settings, elapsed_seconds=1.0)
            prompts = [{"id": pid, "prompt": f"fixture {pid}"} for pid in ("a", "b")]
            source.write_text("".join(json.dumps(r) + "\n" for r in rows))
            source.with_suffix(".manifest.json").write_text(json.dumps({**settings, "prompts": prompts, "seeds": list(range(1, 11))}))
            positives = sum(row["playable"] for row in rows)
            source.with_suffix(".summary.json").write_text(json.dumps({"completed_scenes": 20, "playable": positives,
                "unplayable": len(rows) - positives, "unique_layouts": 20, "layouts_with_conflicting_labels": 0, "historical_failed_attempts": 0}))
            splits = {"train": [sample("t", 1, 100, 0), sample("t", 2, 101, 1)],
                      "validation": [sample("v", 1, 110, 0)], "test": [sample("w", 1, 120, 1)]}
            prepared = root / "prepared"
            prepared.mkdir()
            (prepared / "splits.json").write_text("{}")
            split_hash = file_hash(prepared / "splits.json")
            selection = {"records": [{**p, "group": "fixture"} for p in prompts],
                "group_counts": {"fixture": 2}, "holdout_protection": {"splits_sha256": split_hash,
                "protected_evaluated_layout_sha256": [hashlib.sha256(layout_key(r).encode()).hexdigest()
                    for r in splits["validation"] + splits["test"]]}}
            selection_path = root / "selection.json"
            selection_path.write_text(json.dumps(selection))
            before = source.read_bytes()
            with patch("evaluate_expansion.load_prepared", return_value=(splits, {"splits_sha256": split_hash})), redirect_stdout(io.StringIO()):
                audit = evaluate(source, selection_path, prepared, root / "audit")
            self.assertEqual(audit["unique_full_layouts"], 20)
            self.assertEqual(audit["overall"]["unique_layouts"], 19)
            self.assertEqual(audit["records_in_conflicting_layouts"], 2)
            self.assertEqual(audit["training_screen"]["eligible_expansion"]["records"], 18)
            self.assertEqual(source.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
