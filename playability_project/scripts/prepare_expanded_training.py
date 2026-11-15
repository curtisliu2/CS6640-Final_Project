"""Add screened V3 training records while preserving the V2 held-out sets."""

import argparse
import hashlib
import json
from pathlib import Path

from build_dataset import read_jsonl
from prepare_dataset import (connected_groups, file_hash, layout_key, load_prepared,
                             record_id, split_summary, validate_records, validate_splits)
from prepare_expansion_prompts import signature

PROJECT = Path(__file__).resolve().parents[1]


def merge_training(original, expansion, eligible_ids):
    """Never move, regenerate, relabel, or replace any held-out record."""
    known = {record_id(r) for r in expansion}
    if not eligible_ids <= known:
        raise ValueError("Eligibility refers to unknown expansion records")
    additions = [r for r in expansion if record_id(r) in eligible_ids]
    heldout = original["validation"] + original["test"]
    protected_prompts = {signature(r["prompt"]) for r in heldout}
    protected_layouts = {layout_key(r) for r in heldout}
    if any(signature(r["prompt"]) in protected_prompts or layout_key(r) in protected_layouts for r in additions):
        raise ValueError("Unsafe expansion: held-out prompt or layout overlap")
    result = {"train": original["train"] + additions,
              "validation": original["validation"][:], "test": original["test"][:]}
    rows = [r for split in result.values() for r in split]
    validate_records(rows)
    validate_splits(result, rows)
    labels = {}
    for row in result["train"]:
        key = layout_key(row)
        if key in labels and labels[key] != row["playable"]:
            raise ValueError("Unsafe expansion: inconsistent training labels")
        labels[key] = row["playable"]
    return result


def prepare_expanded(original_dir, source, audit_dir, output_dir):
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Prepared output must be empty; existing experiments are preserved")
    original, original_manifest = load_prepared(original_dir)
    audit = json.loads((audit_dir / "audit.json").read_text())
    if file_hash(source) != audit["source_sha256"]:
        raise ValueError("Expansion changed after screening")
    if original_manifest["splits_sha256"] != audit["fixed_splits_sha256"]:
        raise ValueError("Original splits differ from the eligibility audit")
    expansion = read_jsonl(source)
    eligible_ids = set(json.loads((audit_dir / "eligible_expansion_ids.json").read_text()))
    if len(eligible_ids) != audit["training_screen"]["eligible_expansion"]["records"]:
        raise ValueError("Eligibility count differs from audit")
    splits = merge_training(original, expansion, eligible_ids)
    rows = [r for split in splits.values() for r in split]
    excluded = read_jsonl(original_dir / "quarantine.jsonl") + [r for r in expansion if record_id(r) not in eligible_ids]
    sources = {"v2_raw_sha256": original_manifest["source_sha256"],
               "v3_raw_sha256": audit["source_sha256"]}
    source_digest = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    groups = connected_groups(rows)
    assignments = {name: [record_id(r) for r in split] for name, split in splits.items()}
    original_spec = json.loads((original_dir / "splits.json").read_text())
    for name in ("validation", "test"):
        if assignments[name] != original_spec["assignments"][name] or splits[name] != original[name]:
            raise ValueError(f"Held-out records or order changed: {name}")
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, records in (("cleaned.jsonl", rows), ("quarantine.jsonl", excluded)):
        (output_dir / name).write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    spec = {"schema_version": 1, "seed": original_spec["seed"],
            "policy": "Only train is expanded; original held-out IDs, records, labels, and order are unchanged",
            "assignments": assignments,
            "prompt_groups": {key: sorted({r["prompt_id"] for r in group}) for key, group in groups.items()}}
    (output_dir / "splits.json").write_text(json.dumps(spec, indent=2) + "\n")
    manifest = {
        "schema_version": 1, "source": "Original V2 cohort plus screened V3 training additions",
        "source_sha256": source_digest,
        "source_sha256_definition": "SHA256 of json.dumps(source_inputs, sort_keys=True).encode(); binds both raw sources",
        "source_inputs": sources,
        "original_prepared_dir": str(original_dir.resolve()), "expansion_source": str(source.resolve()),
        "original_splits_sha256": original_manifest["splits_sha256"],
        "eligibility_audit_sha256": file_hash(audit_dir / "audit.json"),
        "eligibility_ids_sha256": file_hash(audit_dir / "eligible_expansion_ids.json"),
        "preparation_code_sha256": file_hash(Path(__file__)),
        "cleaned_sha256": file_hash(output_dir / "cleaned.jsonl"),
        "quarantine_sha256": file_hash(output_dir / "quarantine.jsonl"),
        "splits_sha256": file_hash(output_dir / "splits.json"), "split_seed": original_spec["seed"],
        "cleaning_policy": "Reuse original clean cohort and audited V3 eligibility; quarantine all excluded V3 records and preserve original ambiguous records",
        "split_policy": "Append eligible records only to train. Preserve held-out records and order exactly. Check prompt, evaluated layout, and content-signature leakage.",
        "raw_records": original_manifest["raw_records"] + len(expansion),
        "clean_records": len(rows), "quarantined_records": len(excluded),
        "added_training_records": len(eligible_ids), "groups": len(groups),
        "splits": {name: split_summary(split) for name, split in splits.items()},
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    loaded, _ = load_prepared(output_dir)
    assert loaded["validation"] == original["validation"] and loaded["test"] == original["test"]
    assert file_hash(source) == audit["source_sha256"]
    assert file_hash(original_dir / "splits.json") == original_manifest["splits_sha256"]
    print(json.dumps(manifest["splits"], indent=2))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-dir", type=Path, default=PROJECT / "data/main_v2_prepared")
    parser.add_argument("--source", type=Path, default=PROJECT / "data/main_dataset_v3_10000.jsonl")
    parser.add_argument("--audit-dir", type=Path, default=PROJECT / "data/main_v3_evaluation")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "data/main_v3_training_prepared")
    args = parser.parse_args()
    prepare_expanded(args.original_dir, args.source, args.audit_dir, args.output_dir)


if __name__ == "__main__":
    main()
