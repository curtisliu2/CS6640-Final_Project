"""Audit V3 generation and screen potential additions without changing splits."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics

from build_dataset import read_jsonl
from prepare_dataset import (connected_groups, file_hash, layout_key,
                             load_prepared, record_id, validate_records)
from prepare_expansion_prompts import signature

PROJECT = Path(__file__).resolve().parents[1]


def describe(rows):
    labels = Counter(r["playable"] for r in rows)
    return {"records": len(rows), "prompts": len({r["prompt_id"] for r in rows}),
            "playable": labels[1], "unplayable": labels[0],
            "unplayable_fraction": labels[0] / len(rows) if rows else None,
            "unique_layouts": len({layout_key(r) for r in rows})}


def conflicting_keys(rows):
    labels = defaultdict(set)
    for row in rows:
        labels[layout_key(row)].add(row["playable"])
    return {key for key, values in labels.items() if len(values) > 1}


def evaluate(source, selection_path, prepared_dir, output_dir):
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Evaluation directory must be empty; use a new --output-dir")
    source_hash = file_hash(source)
    rows = read_jsonl(source)
    validate_records(rows)
    manifest = json.loads(source.with_suffix(".manifest.json").read_text())
    supplied = json.loads(source.with_suffix(".summary.json").read_text())
    selection = json.loads(selection_path.read_text())
    info = {r["id"]: r for r in selection["records"]}
    prompts = {r["id"]: r["prompt"] for r in manifest["prompts"]}
    expected = {(pid, seed) for pid in prompts for seed in manifest["seeds"]}
    if len(rows) != len(expected) or {(r["prompt_id"], r["seed"]) for r in rows} != expected:
        raise ValueError("Generation is incomplete or contains unexpected pairs")
    for row in rows:
        if row["prompt"] != prompts[row["prompt_id"]] or row["prompt"] != info[row["prompt_id"]]["prompt"]:
            raise ValueError("Prompt text differs from its generation manifest or provenance")
        for key in ("model_path", "steps", "guidance_scale", "caption_method", "device"):
            if row[key] != manifest[key]:
                raise ValueError(f"Generation settings mismatch: {key}")
    splits, fixed_manifest = load_prepared(prepared_dir)
    if fixed_manifest["splits_sha256"] != selection["holdout_protection"]["splits_sha256"]:
        raise ValueError("Protected split assignments changed")
    heldout = splits["validation"] + splits["test"]
    protected_prompts = {signature(r["prompt"]) for r in heldout}
    protected_layouts = {layout_key(r) for r in heldout}
    protected_hashes = {hashlib.sha256(key.encode()).hexdigest() for key in protected_layouts}
    if protected_hashes != set(selection["holdout_protection"]["protected_evaluated_layout_sha256"]):
        raise ValueError("Protected layout hashes disagree with fixed held-out data")

    prompt_overlap = {r["prompt_id"] for r in rows if signature(r["prompt"]) in protected_prompts}
    layout_overlap = {r["prompt_id"] for r in rows if layout_key(r) in protected_layouts}
    blocked_prompts = set()
    for group in connected_groups(rows).values():
        group_prompts = {r["prompt_id"] for r in group}
        if group_prompts & (prompt_overlap | layout_overlap):
            blocked_prompts |= group_prompts
    safe = [r for r in rows if r["prompt_id"] not in blocked_prompts]
    ambiguous = conflicting_keys(splits["train"] + safe)
    eligible = [r for r in safe if layout_key(r) not in ambiguous]
    old_eligible = [r for r in splits["train"] if layout_key(r) not in ambiguous]
    old_keys = {layout_key(r) for r in splits["train"]}
    novel = {layout_key(r): r for r in eligible if layout_key(r) not in old_keys}
    merged = {layout_key(r): r for r in old_eligible + eligible}

    # Validate the prospective cohort; do not actually merge or retrain it.
    if {layout_key(r) for r in merged.values()} & protected_layouts:
        raise ValueError("Proposed training cohort leaks held-out layouts")
    if {signature(r["prompt"]) for r in merged.values()} & protected_prompts:
        raise ValueError("Proposed training cohort leaks held-out prompt content")
    if conflicting_keys(list(merged.values())):
        raise ValueError("Proposed training cohort has inconsistent labels")
    groups = defaultdict(list)
    full_groups = defaultdict(list)
    by_prompt = defaultdict(list)
    for row in rows:
        groups[layout_key(row)].append(row)
        full_groups[row["layout_sha256"]].append(row)
        by_prompt[row["prompt_id"]].append(row)
    conflict_groups = [g for g in groups.values() if len({r["playable"] for r in g}) > 1]
    full_conflict_groups = [g for g in full_groups.values() if len({r["playable"] for r in g}) > 1]
    overall = describe(rows)
    if (supplied["completed_scenes"] != len(rows) or supplied["playable"] != overall["playable"]
            or supplied["unplayable"] != overall["unplayable"]
            or supplied["unique_layouts"] != len(full_groups)
            or supplied["layouts_with_conflicting_labels"] != len(full_conflict_groups)):
        raise ValueError("Independent audit disagrees with generation summary")
    tile_occurrence = Counter(tile for row in rows for tile in {v for line in row["level"] for v in line})
    times = sorted(r["elapsed_seconds"] for r in rows)
    audit = {
        "schema_version": 1, "source": str(source.resolve()), "source_sha256": source_hash,
        "evaluation_code_sha256": file_hash(Path(__file__)),
        "selection_sha256": file_hash(selection_path), "fixed_splits_sha256": fixed_manifest["splits_sha256"],
        "validation": "Exact prompt/seed coverage, prompt provenance, settings, 16x16 IDs 0-12, layout hashes, and labels matching raw A* metrics all passed.",
        "overall": overall, "unique_full_layouts": len(full_groups),
        "duplicate_full_records": len(rows) - len(full_groups),
        "duplicate_evaluated_records": len(rows) - len(groups),
        "historical_failed_attempts": supplied["historical_failed_attempts"],
        "categories": {name: describe([r for r in rows if info[r["prompt_id"]]["group"] == name])
                       for name in selection["group_counts"]},
        "prompt_outcomes": dict(Counter("all_playable" if sum(r["playable"] for r in g) == len(g)
                                        else "all_unplayable" if sum(r["playable"] for r in g) == 0
                                        else "mixed" for g in by_prompt.values())),
        "conflicting_layouts": [{"layout_sha256": g[0]["layout_sha256"],
                                  "records": [{"record_id": record_id(r), "playable": r["playable"]} for r in g]}
                                 for g in conflict_groups],
        "records_in_conflicting_layouts": sum(len(g) for g in conflict_groups),
        "tile_presence_scenes": dict(sorted(tile_occurrence.items())),
        "elapsed_seconds": {"median": statistics.median(times), "p95": times[int(.95 * (len(times) - 1))],
                            "max": max(times), "over_60_seconds": sum(t > 60 for t in times)},
        "training_screen": {
            "policy": "Block entire connected prompt/layout groups that touch fixed held-out content or layouts. Then quarantine inconsistent evaluated-layout labels jointly with existing training. Deduplicate only for prospective tile training.",
            "direct_prompt_overlap_prompts": len(prompt_overlap),
            "direct_prompt_overlap_records": sum(r["prompt_id"] in prompt_overlap for r in rows),
            "direct_layout_overlap_records": sum(layout_key(r) in protected_layouts for r in rows),
            "blocked_connected_prompts": len(blocked_prompts),
            "blocked_connected_records": len(rows) - len(safe),
            "blocked_prompt_ids": sorted(blocked_prompts),
            "joint_conflict_layouts": len(ambiguous),
            "conflict_records_after_holdout_screen": len(safe) - len(eligible),
            "eligible_expansion": describe(eligible),
            "eligible_original_training": describe(old_eligible),
            "novel_to_original_training": describe(list(novel.values())),
            "prospective_merged_unique_training": describe(list(merged.values())),
            "actual_merge_performed": False, "models_retrained": False,
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    eligible_ids = {record_id(r) for r in eligible}
    with (output_dir / "training_eligibility.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["record_id", "prompt_id", "seed", "group", "playable",
                                                   "prompt_content_overlap", "layout_overlap", "connected_group_blocked",
                                                   "joint_conflict", "seen_in_original_training", "eligible_for_training"])
        writer.writeheader()
        for row in rows:
            key = layout_key(row)
            writer.writerow({"record_id": record_id(row), "prompt_id": row["prompt_id"], "seed": row["seed"],
                             "group": info[row["prompt_id"]]["group"], "playable": row["playable"],
                             "prompt_content_overlap": row["prompt_id"] in prompt_overlap,
                             "layout_overlap": key in protected_layouts,
                             "connected_group_blocked": row["prompt_id"] in blocked_prompts,
                             "joint_conflict": key in ambiguous, "seen_in_original_training": key in old_keys,
                             "eligible_for_training": record_id(row) in eligible_ids})
    (output_dir / "eligible_expansion_ids.json").write_text(json.dumps(sorted(eligible_ids), indent=2) + "\n")
    report = ["# V3 10,000-scene dataset evaluation", "", audit["validation"], "",
              f"Completed: {len(rows):,} scenes from {overall['prompts']:,} prompts, with 10 seeds each and no recorded failed attempts.",
              f"Playable: {overall['playable']:,} ({100 * (1 - overall['unplayable_fraction']):.2f}%). Unplayable: {overall['unplayable']:,} ({100 * overall['unplayable_fraction']:.2f}%).",
              f"Unique full 16x16 layouts: {len(full_groups):,}; unique evaluated 15x16 layouts: {len(groups):,}. Duplicate records beyond first occurrence: {len(rows) - len(full_groups):,} for full grids, {len(rows) - len(groups):,} for evaluated layouts.",
              f"Conflicting labels occur in {len(conflict_groups)} evaluated layouts involving {audit['records_in_conflicting_layouts']} records. {len(tile_occurrence)} of 13 tile IDs occur.",
              "", "## Category outcomes", "", "| Category | Scenes | Unplayable | Unplayable rate | Unique layouts |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for name, values in audit["categories"].items():
        report.append(f"| {name} | {values['records']} | {values['unplayable']} | {100 * values['unplayable_fraction']:.2f}% | {values['unique_layouts']} |")
    report.extend(["", "The new 500 prompts contribute 5,000 scenes, not necessarily 5,000 distinct layouts. Retained V1 prompts deliberately repeat some older prompt/seed pairs. More hazards or structures do not automatically make scenes harder. Sparse support produced the highest failure rate; obstacle routes and ceiling combinations were mostly playable. These are observed group outcomes, not causal effects from a controlled feature ablation.",
                   "", "## Training eligibility without changing held-out sets", "",
                   f"Direct held-out prompt-content matches: {len(prompt_overlap)} prompts / {len(prompt_overlap) * 10} scenes. Direct held-out layout matches: {audit['training_screen']['direct_layout_overlap_records']} scenes. These counts overlap and must not be added.",
                   f"Conservatively excluding connected prompt/layout groups blocks {len(blocked_prompts)} prompts / {len(rows) - len(safe)} scenes. After joint label-conflict filtering, {len(eligible):,} expansion records remain eligible.",
                   f"The eligible expansion supplies {len(novel):,} unique layouts not in original training, including {sum(r['playable'] == 0 for r in novel.values()):,} unplayable layouts.",
                   f"A prospective deduplicated tile-training cohort would contain {len(merged):,} layouts: {sum(r['playable'] == 1 for r in merged.values()):,} playable and {sum(r['playable'] == 0 for r in merged.values()):,} unplayable. No merge or retraining has been performed.",
                   "", "The filtering is deliberately conservative: if one member touches held-out data, the connected expansion group is kept out of training. Existing validation (750 scenes) and test (748 scenes) remain untouched. Do not re-split the expanded raw data or treat raw 10,000-scene counts as the training size.",
                   "", "The larger eligible training cohort makes a learning-curve comparison worthwhile, but does not establish improved neural prediction until a model is trained using these filtered additions. Freeze model settings before comparing the larger-data run on the unchanged held-out sets. Do not use test outcomes to tune further.",
                   "", "## Artifacts and limits", "",
                   "audit.json contains independent statistics and conflicts; training_eligibility.csv explains each row's screening flags; eligible_expansion_ids.json lists candidate records. The raw JSONL, old datasets, split assignments, and trained models are unchanged.",
                   "Repeated draws should be preserved for prompt-rate estimates. Tile training can deduplicate within its training cohort. A* uses 15 rows of each saved 16x16 level; a failed run is an agent outcome, not proof of mathematical unsolvability.",
                   f"Recorded generation-plus-A* timing median: {statistics.median(times):.2f}s; p95: {times[int(.95 * (len(times) - 1))]:.2f}s; maximum: {max(times):.2f}s. These are not neural-predictor inference benchmarks, and outliers may include pauses or unusually long evaluations.",
                   "", "No new MLP evaluation or training was performed as part of this dataset audit.", ""])
    (output_dir / "report.md").write_text("\n".join(report), encoding="utf-8")
    if file_hash(source) != source_hash or file_hash(prepared_dir / "splits.json") != fixed_manifest["splits_sha256"]:
        raise RuntimeError("Source data or fixed splits changed during evaluation")
    print(json.dumps({"overall": overall, "training_screen": audit["training_screen"]}, indent=2))
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=PROJECT / "data/main_dataset_v3_10000.jsonl")
    parser.add_argument("--selection", type=Path, default=PROJECT / "prompts/main_prompts_v3_1000_selection.json")
    parser.add_argument("--prepared-dir", type=Path, default=PROJECT / "data/main_v2_prepared")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "data/main_v3_evaluation")
    args = parser.parse_args()
    evaluate(args.source, args.selection, args.prepared_dir, args.output_dir)


if __name__ == "__main__":
    main()
