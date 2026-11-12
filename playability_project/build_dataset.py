"""Build/resume the regular-caption pilot: 50 prompts x seeds 1 through 10."""

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import time

from test_pipeline import generate_and_evaluate, load_pipeline

PROJECT = Path(__file__).resolve().parent


def read_jsonl(path):
    """Refuse damaged records instead of silently skipping completed work."""
    if not path.exists():
        return []
    records = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON in {path}, line {number}; repair it before resuming") from error
    return records


def append_record(path, record):
    """Persist each result immediately, including after a line without final LF."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if handle.tell():
            handle.seek(-1, os.SEEK_END)
            if handle.read(1) != b"\n":
                handle.write(b"\n")
        handle.write((json.dumps(record) + "\n").encode("utf-8"))
        handle.flush()
        os.fsync(handle.fileno())


def summarize(records, expected, errors):
    """Report class balance and exact tile-layout duplication."""
    labels = Counter(row["playable"] for row in records)
    by_prompt = defaultdict(Counter)
    layouts = defaultdict(list)
    for row in records:
        by_prompt[row["prompt_id"]][row["playable"]] += 1
        layouts[json.dumps(row["level"], separators=(",", ":"))].append(row)
    return {
        "expected_scenes": expected,
        "completed_scenes": len(records),
        "remaining_scenes": expected - len(records),
        "playable": labels[1], "unplayable": labels[0],
        "playable_fraction": labels[1] / len(records) if records else None,
        "unique_layouts": len(layouts),
        "duplicate_scenes": len(records) - len(layouts),
        "layouts_with_conflicting_labels": sum(
            len({row["playable"] for row in group}) > 1 for group in layouts.values()
        ),
        "historical_failed_attempts": len(errors),
        "unresolved_failed_scenes": len(
            {(r["prompt_id"], r["seed"]) for r in errors}
            - {(r["prompt_id"], r["seed"]) for r in records}
        ),
        "by_prompt": {
            key: {"completed": sum(counts.values()), "playable": counts[1],
                  "unplayable": counts[0], "playable_fraction": counts[1] / sum(counts.values())}
            for key, counts in sorted(by_prompt.items())
        },
    }


def build_dataset(prompts, output, settings, seeds, max_scenes=None):
    """Skip successful pairs on resume; retry failures on the next invocation."""
    manifest_path = output.with_suffix(".manifest.json")
    errors_path = output.with_suffix(".errors.jsonl")
    summary_path = output.with_suffix(".summary.json")
    manifest = {"schema_version": 1, "prompts": prompts, "seeds": seeds, **settings}
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Prompts or settings changed. Use a different --output path.")
    elif output.exists() or errors_path.exists():
        raise ValueError("Existing data has no manifest. Use a different --output path.")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    records = read_jsonl(output)
    errors = read_jsonl(errors_path)
    expected_pairs = {(p["id"], seed) for p in prompts for seed in seeds}
    done = {(row["prompt_id"], row["seed"]) for row in records}
    if len(done) != len(records) or not done <= expected_pairs:
        raise ValueError("Output contains duplicate or unexpected prompt/seed pairs.")
    pending = [(p, seed) for p in prompts for seed in seeds if (p["id"], seed) not in done]
    if max_scenes is not None:
        pending = pending[:max_scenes]
    print(f"Completed: {len(done)}/{len(expected_pairs)}; attempting {len(pending)} scenes", flush=True)
    pipe = load_pipeline(settings["model_path"], settings["device"]) if pending else None
    if pipe is not None and any(row.get("actual_device") != str(pipe.device) for row in records):
        raise ValueError("Resolved device differs from existing records; use a different output.")
    try:
        for prompt, seed in pending:
            started = time.perf_counter()
            log = io.StringIO()
            metadata = {
                "prompt_id": prompt["id"], "prompt": prompt["prompt"], "seed": seed,
                **settings, "actual_device": str(pipe.device),
                "evaluator": "NESMarioEval.jar", "evaluated_rows": "bottom 15 of 16",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }
            try:
                with redirect_stdout(log):
                    result = generate_and_evaluate(
                        prompt["prompt"], settings["model_path"], seed,
                        settings["steps"], settings["device"], pipe=pipe, verbose=False,
                    )
            except Exception as error:
                failure = {**metadata, "error_type": type(error).__name__,
                           "error": str(error), "console_output": log.getvalue(),
                           "elapsed_seconds": time.perf_counter() - started}
                append_record(errors_path, failure)
                errors.append(failure)
                print(f"{prompt['id']} seed={seed}: FAILED {error}", flush=True)
                # CUDA failures may leave the device unusable. Preserve work and stop.
                if "cuda" in str(error).lower() or isinstance(error, MemoryError):
                    raise
                continue
            record = {**metadata, "level": result["level"].tolist(),
                      "playable": result["playable"], "astar_output": result["astar_output"],
                      "elapsed_seconds": time.perf_counter() - started}
            record["layout_sha256"] = hashlib.sha256(
                json.dumps(record["level"], separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            append_record(output, record)
            records.append(record)
            print(f"[{len(records)}/{len(expected_pairs)}] {prompt['id']} seed={seed}: "
                  f"playable={record['playable']} ({record['elapsed_seconds']:.2f}s)", flush=True)
    finally:
        summary = summarize(records, len(expected_pairs), errors)
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {len(records)} scenes: {summary['playable']} playable, "
              f"{summary['unplayable']} unplayable; {summary['duplicate_scenes']} duplicates.")
        print(f"Summary: {summary_path}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, default=PROJECT / "prompts/pilot_prompts.json")
    parser.add_argument("--output", type=Path, default=PROJECT / "data/pilot_dataset.jsonl")
    parser.add_argument("--model-path", default="schrum2/MarioDiffusion-MLM-regular0")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seeds-per-prompt", type=int, default=10)
    parser.add_argument("--max-scenes", type=int, help="Limit new attempts; rerun without this option to finish")
    args = parser.parse_args()
    if args.steps <= 0 or args.seeds_per_prompt <= 0 or (args.max_scenes is not None and args.max_scenes <= 0):
        parser.error("Steps, seed count, and max scenes must be positive")
    if "absence" in args.model_path.lower() or "negative" in args.model_path.lower():
        parser.error("This builder supports regular-caption checkpoints only")
    prompts = json.loads(args.prompts.read_text(encoding="utf-8"))
    if not isinstance(prompts, list) or not prompts:
        parser.error("Prompt file must contain a nonempty list")
    for prompt in prompts:
        if not isinstance(prompt, dict) or any(
            not isinstance(prompt.get(key), str) or not prompt[key].strip() for key in ("id", "prompt")
        ):
            parser.error("Each prompt needs nonempty string id and prompt fields")
    if len({p["id"] for p in prompts}) != len(prompts) or len({p["prompt"] for p in prompts}) != len(prompts):
        parser.error("Prompt IDs and texts must be unique")
    settings = {"model_path": args.model_path, "device": args.device,
                "steps": args.steps, "guidance_scale": 7.5, "caption_method": "regular"}
    summary = build_dataset(prompts, args.output, settings,
                            list(range(1, args.seeds_per_prompt + 1)), args.max_scenes)
    if summary["unresolved_failed_scenes"]:
        raise SystemExit("Some scenes failed. Inspect the errors file and rerun to retry them.")


if __name__ == "__main__":
    main()
