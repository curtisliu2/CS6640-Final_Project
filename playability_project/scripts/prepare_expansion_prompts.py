"""Extend V1 to 1,000 distinct prompts using supported regular-caption phrases."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import random

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parent


def clauses(text):
    return [part.strip() for part in text.split(".") if part.strip()]


def signature(text):
    return tuple(sorted(part.lower() for part in clauses(text) if "floor" not in part.lower()))


PATTERNS = [
    ("ceiling", "ceiling"), ("enemy", "enem"), ("question", "question block"),
    ("cannon", "cannon"), ("coin_line", "coin line"), ("coin", "coin"),
    ("platform", "platform"), ("ascending", "ascending staircase"),
    ("descending", "descending staircase"), ("upside_pipe", "upside down pipe"),
    ("pipe", "pipe"), ("rectangular", "rectangular block cluster"),
    ("irregular", "irregular block cluster"), ("tower", "tower"),
    ("loose", "loose block"),
]


def make_recombined(theme, pools, rng):
    """One count per topic; no new tile types or unsupported positional terms."""
    supports = ["platform", "ascending", "descending", "rectangular", "irregular", "tower"]
    hazards = ["cannon", "pipe", "upside_pipe"]
    chosen = {"enemy"}
    if theme == "sparse_support":
        chosen.add(rng.choice(["question", "loose"]))
        if rng.random() < 0.65:
            chosen.add(rng.choice(["coin", "coin_line"]))
        if rng.random() < 0.40:
            chosen.add("platform")
    elif theme == "obstacle_routes":
        chosen.add(rng.choice(hazards))
        chosen.add(rng.choice(supports))
        if rng.random() < 0.60:
            chosen.add(rng.choice(["question", "loose"]))
        if rng.random() < 0.35:
            chosen.add(rng.choice(hazards))
    elif theme == "ceiling_obstacles":
        chosen.update(["ceiling", rng.choice(hazards), rng.choice(supports)])
        if rng.random() < 0.60:
            chosen.add(rng.choice(["question", "loose", "ascending", "descending"]))
    elif theme == "mixed_structures":
        chosen.update(rng.sample(supports, 2))
        chosen.add(rng.choice(hazards))
        if rng.random() < 0.70:
            chosen.add(rng.choice(["question", "loose"]))
        if rng.random() < 0.30:
            chosen.add(rng.choice(["coin", "coin_line"]))
    else:
        raise ValueError(theme)
    return ". ".join(rng.choice(pools[name]) for name, _ in PATTERNS if name in chosen) + "."


def prepare_expansion():
    folder = PROJECT / "prompts"
    output = folder / "main_prompts_v3_1000.json"
    metadata_path = folder / "main_prompts_v3_1000_selection.json"
    if output.exists() or metadata_path.exists():
        raise ValueError("Expansion prompt files already exist; refusing to overwrite")
    source = ROOT / "MarioDiffusion Clone/datasets/Mar1and2_LevelsAndCaptions-regular-train.json"
    base_path = folder / "main_prompts_v1.json"
    base = json.loads(base_path.read_text())
    assert len(base) == 500
    captions = sorted({r["caption"].strip() for r in json.loads(source.read_text()) if r["caption"].strip()})
    vocabulary = {phrase for text in captions for phrase in clauses(text)}
    pools = {name: [] for name, _ in PATTERNS}
    for phrase in sorted(vocabulary):
        if "floor" in phrase or "broken" in phrase:
            continue
        for name, pattern in PATTERNS:
            if pattern in phrase:
                pools[name].append(phrase)
                break
    assert all(pools.values())
    old_files = [base_path, folder / "main_prompts.json", folder / "pilot_prompts.json",
                 folder / "pilot_prompts_floor_defined.json"]
    used = {signature(r["prompt"]) for path in old_files for r in json.loads(path.read_text())}
    rng = random.Random(6643)
    additions = []
    available = {}
    for caption in captions:
        key = signature(caption)
        if key and key not in used:
            available.setdefault(key, caption)
    candidates = sorted(available.values())
    rng.shuffle(candidates)
    for parent in candidates[:150]:
        text = ". ".join(part for part in clauses(parent) if "floor" not in part) + "."
        additions.append({"prompt": text, "group": "unused_source_caption", "source_caption": parent})
        used.add(signature(text))
    assert len(additions) == 150
    for theme, target in (("sparse_support", 75), ("obstacle_routes", 100),
                          ("ceiling_obstacles", 75), ("mixed_structures", 100)):
        added = 0
        for _ in range(20000):
            text = make_recombined(theme, pools, rng)
            key = signature(text)
            if key in used:
                continue
            assert all(part in vocabulary for part in clauses(text))
            additions.append({"prompt": text, "group": theme, "source_caption": None})
            used.add(key)
            added += 1
            if added == target:
                break
        assert added == target, f"Insufficient unique combinations: {theme}"
    rng.shuffle(additions)
    expanded = base + [{"id": f"m3_{i:04d}", "prompt": item["prompt"]}
                       for i, item in enumerate(additions, 501)]

    # Flag existing held-out content before the expansion is ever used to train.
    prepared = PROJECT / "data/main_v2_prepared"
    split_spec = json.loads((prepared / "splits.json").read_text())
    manifest = json.loads((prepared / "manifest.json").read_text())
    heldout_records = set(split_spec["assignments"]["validation"] + split_spec["assignments"]["test"])
    clean = [json.loads(line) for line in (prepared / "cleaned.jsonl").read_text().splitlines() if line.strip()]
    heldout = [r for r in clean if f"{r['prompt_id']}:{r['seed']}" in heldout_records]
    protected_signatures = {signature(r["prompt"]) for r in heldout}
    protected_layouts = sorted({hashlib.sha256(json.dumps(r["level"][-15:], separators=(",", ":")).encode()).hexdigest() for r in heldout})
    records = []
    for i, row in enumerate(expanded):
        inherited = i < 500
        item = {"group": "retained_v1", "source_caption": None} if inherited else additions[i - 500]
        records.append({**row, "origin": "v1" if inherited else "new", "group": item["group"],
                        "source_caption": item["source_caption"],
                        "matches_existing_heldout_prompt_content": signature(row["prompt"]) in protected_signatures})
    assert len(expanded) == len({r["id"] for r in expanded}) == len({r["prompt"] for r in expanded}) == 1000
    assert len({signature(r["prompt"]) for r in expanded}) == 1000
    assert expanded[:500] == base
    assert not any("floor" in r["prompt"] for r in expanded[500:])
    assert not any(r["matches_existing_heldout_prompt_content"] for r in records[500:])
    metadata = {
        "version": 3, "selection_seed": 6643, "base": base_path.relative_to(ROOT).as_posix(),
        "base_sha256": hashlib.sha256(base_path.read_bytes()).hexdigest(),
        "source": source.relative_to(ROOT).as_posix(), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "preparation_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "policy": "Retain V1's 500 prompts unchanged; add 150 unused source-derived descriptions and 350 supported-phrase structural combinations. All additions omit floor descriptions and exclude content signatures of previous prompt sets.",
        "group_counts": dict(Counter(r["group"] for r in records)),
        "floor_defined_prompts": sum("floor" in r["prompt"] for r in expanded),
        "seeds_per_prompt": 10, "generation_target": 10000,
        "supported_phrase_pools": pools,
        "expected_labels": "Unknown until generated and evaluated by A*. Prompt categories are not labels.",
        "holdout_protection": {
            "splits_sha256": manifest["splits_sha256"],
            "prompt_overlap_ids": [r["id"] for r in records if r["matches_existing_heldout_prompt_content"]],
            "new_prompt_overlaps": 0,
            "protected_evaluated_layout_sha256": protected_layouts,
            "training_policy": "Do not merge this raw expansion directly into training. Exclude held-out prompt content and screen every generated bottom-15-row layout against the protected held-out layouts; handle cross-dataset duplicates/conflicting labels before training. Do not alter fixed validation/test assignments.",
            "layout_screening_pending": True,
        },
        "records": records,
    }
    output.write_text(json.dumps(expanded, indent=2) + "\n", encoding="utf-8")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(expanded)} prompts: 500 retained + 500 new.")
    print("Groups:", metadata["group_counts"])
    print("Existing held-out prompt overlaps (retained V1 only):", len(metadata["holdout_protection"]["prompt_overlap_ids"]))
    print("New prompt overlap with protected held-out content: 0")
    print("Prompt file:", output)


if __name__ == "__main__":
    prepare_expansion()
