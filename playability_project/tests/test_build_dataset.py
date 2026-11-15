"""Check dataset persistence and resume without downloading a model."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from contextlib import redirect_stdout
import io
import json
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import build_dataset as builder


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name) / "pilot.jsonl"
        self.prompts = [{"id": "p001", "prompt": "full floor."}]
        self.settings = {"model_path": "test-model", "device": "cpu", "steps": 30,
                         "guidance_scale": 7.5, "caption_method": "regular"}

    def run_builder(self, **kwargs):
        with redirect_stdout(io.StringIO()):
            return builder.build_dataset(self.prompts, self.output, self.settings, [1, 2], **kwargs)

    @patch.object(builder, "load_pipeline", return_value=SimpleNamespace(device="cpu"))
    @patch.object(builder, "generate_and_evaluate")
    def test_failure_retry_resume_and_single_load(self, generate, load):
        level = SimpleNamespace(tolist=lambda: [[0] * 16 for _ in range(16)])
        result = {"level": level, "playable": 1, "astar_output": "beaten:true"}
        generate.side_effect = [result, RuntimeError("A* missing beaten metric")]
        summary = self.run_builder()
        self.assertEqual(load.call_count, 1)
        self.assertEqual(summary["completed_scenes"], 1)
        self.assertEqual(summary["unresolved_failed_scenes"], 1)
        self.assertEqual(len(builder.read_jsonl(self.output)), 1)
        failure = builder.read_jsonl(self.output.with_suffix(".errors.jsonl"))[0]
        self.assertNotIn("playable", failure)

        generate.side_effect = None
        generate.return_value = {**result, "playable": 0, "astar_output": "beaten:false"}
        summary = self.run_builder()
        self.assertEqual(generate.call_args.args[2], 2)  # Retry only the failed seed.
        self.assertEqual(summary["completed_scenes"], 2)
        self.assertEqual(summary["unresolved_failed_scenes"], 0)
        self.assertEqual(summary["duplicate_scenes"], 1)
        self.assertEqual(summary["layouts_with_conflicting_labels"], 1)
        self.assertEqual([r["seed"] for r in builder.read_jsonl(self.output)], [1, 2])

        load.reset_mock()
        generate.reset_mock()
        self.run_builder()
        load.assert_not_called()
        generate.assert_not_called()
        self.settings["steps"] = 20
        with self.assertRaisesRegex(ValueError, "settings changed"):
            self.run_builder()
        load.assert_not_called()

    @patch.object(builder, "load_pipeline", return_value=SimpleNamespace(device="cpu"))
    @patch.object(builder, "generate_and_evaluate")
    def test_interruption_keeps_completed_records(self, generate, load):
        level = SimpleNamespace(tolist=lambda: [[0] * 16 for _ in range(16)])
        generate.side_effect = [
            {"level": level, "playable": 1, "astar_output": "beaten:true"},
            KeyboardInterrupt,
        ]
        with self.assertRaises(KeyboardInterrupt):
            self.run_builder()
        self.assertEqual(len(builder.read_jsonl(self.output)), 1)
        summary = json.loads(self.output.with_suffix(".summary.json").read_text())
        self.assertEqual(summary["completed_scenes"], 1)
        self.assertEqual(summary["remaining_scenes"], 1)

    def test_jsonl_append_without_newline_and_corruption(self):
        self.output.write_text('{"seed": 1}', encoding="utf-8")
        builder.append_record(self.output, {"seed": 2})
        self.assertEqual(builder.read_jsonl(self.output), [{"seed": 1}, {"seed": 2}])
        with self.output.open("a", encoding="utf-8") as handle:
            handle.write('{"seed":')
        with self.assertRaisesRegex(ValueError, "line 3"):
            builder.read_jsonl(self.output)


if __name__ == "__main__":
    unittest.main()
