"""Check conflict quarantine, transitive grouping, and fixed-split integrity."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from contextlib import redirect_stdout
import hashlib
import io
import json
from tempfile import TemporaryDirectory
import unittest

from prepare_dataset import (assign_groups, connected_groups, file_hash,
                             load_prepared, prepare, quarantine_conflicts,
                             record_id, validate_splits)


def sample(pid, seed, marker, label):
    level = [[0] * 16 for _ in range(16)]
    level[14][:2] = [marker // 13, marker % 13]
    return {"prompt_id": pid, "seed": seed, "prompt": f"fixture {pid}",
            "level": level, "playable": label,
            "astar_output": "beaten:" + ("true" if label else "false"),
            "layout_sha256": hashlib.sha256(json.dumps(level, separators=(",", ":")).encode()).hexdigest()}


class PreparationTests(unittest.TestCase):
    def test_conflicts_use_evaluated_rows_even_if_top_row_differs(self):
        a, b = sample("a", 1, 1, 0), sample("b", 1, 1, 1)
        b["level"][0][0] = 8
        good = sample("c", 1, 2, 1)
        clean, quarantine = quarantine_conflicts([a, b, good])
        self.assertEqual(clean, [good])
        self.assertEqual(quarantine, [a, b])

    def test_transitive_groups_and_reproducible_assignment(self):
        rows = [sample("a", 1, 1, 1), sample("a", 2, 2, 0),
                sample("b", 1, 2, 0), sample("b", 2, 3, 1), sample("c", 1, 3, 1)]
        rows += [sample(f"p{i}", 1, 10 + i, i % 2) for i in range(20)]
        groups = connected_groups(rows)
        self.assertTrue(any({"a", "b", "c"} == {r["prompt_id"] for r in g} for g in groups.values()))
        first, second = assign_groups(groups), assign_groups(groups)
        self.assertEqual(first, second)
        validate_splits(first, rows)
        owners = {r["prompt_id"]: name for name, group in first.items() for r in group}
        self.assertEqual(len({owners[pid] for pid in ("a", "b", "c")}), 1)
        bad = {name: group[:] for name, group in first.items()}
        bad["test"].append(first["train"][0])
        with self.assertRaises(ValueError):
            validate_splits(bad, rows)

    def test_preparation_keeps_source_and_detects_changed_assignments(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source, output = root / "raw.jsonl", root / "prepared"
            rows = [sample(f"p{i}", seed, i * 2 + seed, seed % 2)
                    for i in range(30) for seed in (1, 2)]
            rows += [sample("ambiguous_a", 1, 100, 0), sample("ambiguous_b", 1, 100, 1)]
            source.write_text("".join(json.dumps(row) + "\n" for row in rows))
            before = source.read_bytes()
            with redirect_stdout(io.StringIO()):
                manifest = prepare(source, output)
                prepare(source, output)
            self.assertEqual(source.read_bytes(), before)
            self.assertEqual(manifest["quarantined_records"], 2)
            splits, _ = load_prepared(output)
            self.assertEqual(sum(map(len, splits.values())), 60)
            self.assertEqual(len({record_id(r) for g in splits.values() for r in g}), 60)
            (output / "splits.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "assignments changed"):
                load_prepared(output)


if __name__ == "__main__":
    unittest.main()
