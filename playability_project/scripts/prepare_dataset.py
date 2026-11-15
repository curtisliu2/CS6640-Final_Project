"""Quarantine ambiguous layouts and create fixed prompt/layout grouped splits."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

from build_dataset import read_jsonl
from test_pipeline import parse_playable

PROJECT = Path(__file__).resolve().parents[1]
SPLIT_NAMES = ("train", "validation", "test")
RATIOS = (0.70, 0.15, 0.15)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record_id(row):
    return f"{row['prompt_id']}:{row['seed']}"


def layout_key(row):
    """Match the 15 rows actually used by the agent, retaining 16 in the data."""
    return json.dumps(row["level"][-15:], separators=(",", ":"))


def validate_records(rows):
    if not rows or len({record_id(r) for r in rows}) != len(rows):
        raise ValueError("Empty dataset or duplicate prompt/seed records")
    for row in rows:
        level = row["level"]
        if len(level) != 16 or any(len(line) != 16 for line in level):
            raise ValueError(f"Invalid tile shape: {record_id(row)}")
        if any(type(v) is not int or not 0 <= v < 13 for line in level for v in line):
            raise ValueError(f"Invalid tile ID: {record_id(row)}")
        if type(row["playable"]) is not int or row["playable"] not in (0, 1):
            raise ValueError(f"Invalid label: {record_id(row)}")
        if parse_playable(row["astar_output"]) != row["playable"]:
            raise ValueError(f"Label disagrees with A*: {record_id(row)}")
        digest = hashlib.sha256(json.dumps(level, separators=(",", ":")).encode()).hexdigest()
        if digest != row["layout_sha256"]:
            raise ValueError(f"Layout hash mismatch: {record_id(row)}")


def quarantine_conflicts(rows):
    labels = defaultdict(set)
    for row in rows:
        labels[layout_key(row)].add(row["playable"])
    ambiguous = {key for key, values in labels.items() if len(values) > 1}
    clean = [r for r in rows if layout_key(r) not in ambiguous]
    quarantine = [r for r in rows if layout_key(r) in ambiguous]
    return clean, quarantine


def connected_groups(rows):
    """Link prompts transitively whenever they share an evaluated layout."""
    parent = {r["prompt_id"]: r["prompt_id"] for r in rows}

    def find(pid):
        while parent[pid] != pid:
            parent[pid] = parent[parent[pid]]
            pid = parent[pid]
        return pid

    first_prompt = {}
    for row in rows:
        key = layout_key(row)
        pid = row["prompt_id"]
        if key in first_prompt:
            a, b = find(pid), find(first_prompt[key])
            parent[max(a, b)] = min(a, b)
        else:
            first_prompt[key] = pid
    groups = defaultdict(list)
    for row in rows:
        groups[find(row["prompt_id"])].append(row)
    return dict(sorted(groups.items()))


def group_counts(rows):
    return [sum(r["playable"] == 0 for r in rows),
            sum(r["playable"] == 1 for r in rows),
            len({layout_key(r) for r in rows}), len({r["prompt_id"] for r in rows})]


def assign_groups(groups, seed=6640, attempts=64):
    """Balance label counts, unique layouts, and prompts without breaking groups.

    Only group sizes/class counts enter this stratification objective. No model
    results are used. Try seeded group orders and keep the closest allocation.
    """
    vectors = {key: group_counts(rows) for key, rows in groups.items()}
    totals = [sum(v[d] for v in vectors.values()) for d in range(4)]
    targets = [[ratio * n for n in totals] for ratio in RATIOS]
    weights = (1.0, 1.0, 0.25, 0.10)

    def cost(counts):
        return sum(weights[d] * (counts[s][d] - targets[s][d]) ** 2
                   / max(targets[s][d], 1) for s in range(3) for d in range(4))

    best = None
    for attempt in range(attempts):
        rng = random.Random(seed + attempt)
        order = sorted(groups, key=lambda key: (-len(groups[key]) + rng.random() * 12, key))
        counts = [[0] * 4 for _ in range(3)]
        assignment = {}
        for key in order:
            vector = vectors[key]
            scores = []
            for split in range(3):
                trial = [row[:] for row in counts]
                trial[split] = [a + b for a, b in zip(trial[split], vector)]
                scores.append(cost(trial))
            chosen = min(range(3), key=lambda s: (scores[s], rng.random()))
            assignment[key] = chosen
            counts[chosen] = [a + b for a, b in zip(counts[chosen], vector)]
        score = cost(counts)
        if best is None or score < best[0]:
            best = (score, assignment)
    return {name: [r for key, group in groups.items() if best[1][key] == i for r in group]
            for i, name in enumerate(SPLIT_NAMES)}


def validate_splits(splits, all_rows):
    expected = {record_id(r) for r in all_rows}
    seen_ids, seen_prompts, seen_layouts = set(), set(), set()
    for name in SPLIT_NAMES:
        rows = splits[name]
        ids = {record_id(r) for r in rows}
        prompts = {r["prompt_id"] for r in rows}
        layouts = {layout_key(r) for r in rows}
        if not rows or len(ids) != len(rows):
            raise ValueError(f"Empty split or repeated record IDs: {name}")
        if ids & seen_ids or prompts & seen_prompts or layouts & seen_layouts:
            raise ValueError(f"Record, prompt, or evaluated-layout leakage in {name}")
        if {r["playable"] for r in rows} != {0, 1}:
            raise ValueError(f"Both labels required in {name}")
        seen_ids |= ids
        seen_prompts |= prompts
        seen_layouts |= layouts
    if seen_ids != expected:
        raise ValueError("Split records do not exactly cover the cleaned dataset")


def split_summary(rows):
    counts = group_counts(rows)
    return {"records": len(rows), "prompts": counts[3], "unique_layouts": counts[2],
            "playable": counts[1], "unplayable": counts[0],
            "playable_fraction": counts[1] / len(rows)}


def load_prepared(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    if file_hash(directory / "cleaned.jsonl") != manifest["cleaned_sha256"]:
        raise ValueError("Cleaned dataset changed after preparation")
    if file_hash(directory / "splits.json") != manifest["splits_sha256"]:
        raise ValueError("Fixed split assignments changed after preparation")
    rows = read_jsonl(directory / "cleaned.jsonl")
    spec = json.loads((directory / "splits.json").read_text())
    by_id = {record_id(r): r for r in rows}
    splits = {name: [by_id[key] for key in spec["assignments"][name]] for name in SPLIT_NAMES}
    validate_records(rows)
    validate_splits(splits, rows)
    return splits, manifest


def prepare(source, directory, seed=6640):
    original_hash = file_hash(source)
    if directory.exists() and any(directory.iterdir()):
        splits, manifest = load_prepared(directory)
        if manifest["source_sha256"] != original_hash or manifest["split_seed"] != seed:
            raise ValueError("Source or seed changed; use another output directory")
        print("Existing fixed splits verified; no files overwritten.")
        return manifest
    rows = read_jsonl(source)
    validate_records(rows)
    clean, quarantine = quarantine_conflicts(rows)
    groups = connected_groups(clean)
    splits = assign_groups(groups, seed)
    validate_splits(splits, clean)
    directory.mkdir(parents=True, exist_ok=True)
    for filename, records in (("cleaned.jsonl", clean), ("quarantine.jsonl", quarantine)):
        (directory / filename).write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    split_spec = {"schema_version": 1, "seed": seed, "target_ratios": dict(zip(SPLIT_NAMES, RATIOS)),
                  "assignments": {name: [record_id(r) for r in splits[name]] for name in SPLIT_NAMES},
                  "prompt_groups": {key: sorted({r["prompt_id"] for r in group}) for key, group in groups.items()}}
    (directory / "splits.json").write_text(json.dumps(split_spec, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "schema_version": 1, "source": str(source.resolve()), "source_sha256": original_hash,
        "cleaned_sha256": file_hash(directory / "cleaned.jsonl"),
        "quarantine_sha256": file_hash(directory / "quarantine.jsonl"),
        "splits_sha256": file_hash(directory / "splits.json"), "split_seed": seed,
        "cleaning_policy": "Quarantine every record in any evaluated-bottom-15-row layout group with both labels; do not relabel. Retain all other draws.",
        "split_policy": "Connect prompts sharing evaluated layouts; assign whole connected groups using seeded class-count stratification. No model results used.",
        "raw_records": len(rows), "clean_records": len(clean), "quarantined_records": len(quarantine),
        "quarantined_layout_hashes": sorted({r["layout_sha256"] for r in quarantine}),
        "groups": len(groups), "splits": {name: split_summary(splits[name]) for name in SPLIT_NAMES},
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if file_hash(source) != original_hash:
        raise RuntimeError("Raw source changed during preparation")
    print(json.dumps({key: manifest[key] for key in ("clean_records", "quarantined_records", "splits")}, indent=2))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=PROJECT / "data/main_dataset_v2.jsonl")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "data/main_v2_prepared")
    parser.add_argument("--seed", type=int, default=6640)
    args = parser.parse_args()
    prepare(args.source, args.output_dir, args.seed)


if __name__ == "__main__":
    main()
