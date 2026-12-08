# Prompt sets

| Version | Prompt JSON | Descriptions |
| --- | --- | ---: |
| V1 | [main_prompts_v1.json](main_prompts_v1.json) | 500 |
| **V2** | **[main_prompts.json](main_prompts.json)** | **500** |
| V3 | [main_prompts_v3_1000.json](main_prompts_v3_1000.json) | 1,000 |

**V2 is named `main_prompts.json`; it was not removed or renamed during cleanup.**
These files contain descriptions used to generate datasets. The generated V2
scenes remain locally at `../data/main_dataset_v2.jsonl`; generated data and
checkpoints are Git-ignored.

## Larger V1-based experiment

`main_prompts_v3_1000.json` extends the original V1 set to 1,000 prompts for
10,000 scenes: 500 retained plus 500 new source-derived/recombined descriptions.
See `EXPANSION_1000.md` for the category mix, generation command, and held-out
protection rules. This is a separate experiment; current V2 prompts and trained
model splits remain unchanged.

## Main experiment

`main_prompts.json` is the V2 set: 500 distinct descriptions, with stable IDs
`m2_001`-`m2_500`. It deliberately increases supported enemy-count, cannon, block,
pipe, and structure variety. See `main_prompt_coverage.md` for before/after counts
and the limits of the pretrained tile alphabet.

| Group | Prompts |
| --- | ---: |
| Floor unspecified, 1-2 remaining phrases | 40 |
| Floor unspecified, 3-4 remaining phrases | 160 |
| Floor unspecified, 5+ remaining phrases | 200 |
| Full floor | 25 |
| Floor with one gap | 25 |
| Floor with multiple gaps | 25 |
| Large gap with chunks of floor | 25 |
| **Total** | **500** |

Thus 80% leave floor structure unspecified and 20% retain explicit floor
structure. The set includes enemies, pipes, platforms, stairs, cannons, ceilings,
coins, towers, and different block structures. Counts refer to prompt properties,
not predicted labels; A* must determine the actual class distribution.

Descriptions come from the upstream regular **training** caption file, with
floor clauses removed for the unspecified group. V2 selection uses seed 6642
and prioritizes coverage of underrepresented supported features.
`main_prompts_selection.json` records the source-file hash, quotas, policy, and
the exact source caption for every selected prompt. It is provenance metadata;
the builder reads only `main_prompts.json`.

Both pilot sets are excluded by comparing sorted, lowercased non-floor clauses.
The 500 main prompts also have distinct non-floor clause sets, avoiding repeated
descriptions that differ only by clause order or floor wording. This does not
guarantee distinct generated layouts; inspect duplicates after generation.
Using descriptions from the generator's training captions does not mean the
future predictor has already seen them: predictor splits will be constructed
separately from generated examples.

From the outer project directory, generate 5,000 scenes using seeds 1-10:

```powershell
python playability_project/scripts/build_dataset.py --device cuda --prompts playability_project/prompts/main_prompts.json --output playability_project/data/main_dataset_v2.jsonl
```

V2 generation completed all 5,000 scenes (4,268 playable / 732 unplayable).
See `../data/main_dataset_v2_review.md` for data quality and split recommendations.
V1 was stopped after 130 scenes in
`data/main_dataset.jsonl`; those records and their manifest are unchanged. The
matching original prompts and provenance are archived as `main_prompts_v1.json`
and `main_prompts_v1_selection.json`. To resume V1, use:

```powershell
python playability_project/scripts/build_dataset.py --device cuda --prompts playability_project/prompts/main_prompts_v1.json --output playability_project/data/main_dataset.jsonl
```

Keep V1, V2, and pilot outputs separate. Before training, group examples by prompt and
prevent duplicate tile layouts from crossing splits, even across different
prompts. Neither prompt quotas nor pilot label rates guarantee the main set's
playability ratio.

## Pilot experiments

- `pilot_prompts_floor_defined.json`: the original 50 prompts used for the
  completed `data/pilot_dataset.jsonl` experiment (497 playable / 3 unplayable).
- `pilot_prompts.json`: 50 distinct prompts without floor-description phrases.
  For 48 prompts, other phrases and original IDs are preserved.

`p003` was only "full floor."; it is replaced by "one platform.". `p022` became
identical to `p008` after floor removal; it is replaced by "a few platforms.".
Both replacements occur in the upstream regular training captions. These two
IDs represent new descriptions, not matched baseline comparisons.

Run the revised set into a separate dataset from the outer project directory:

```powershell
python playability_project/scripts/build_dataset.py --device cuda --prompts playability_project/prompts/pilot_prompts.json --output playability_project/data/pilot_floor_unspecified.jsonl
```

This produces up to 500 scenes using the same seeds 1-10, checkpoint, and settings
as the baseline. Use the 48 retained prompt IDs for a paired comparison and report
the two replacement prompts separately. The baseline
data and its manifest remain unchanged. The default old output path intentionally
rejects the changed prompts to prevent mixing experiments.

This run has completed: 356 playable / 144 unplayable and 382 unique layouts,
compared with 497 / 3 and 134 unique layouts in the original pilot. All 500
records were validated. See `../data/pilot_floor_unspecified_report.md` for details.

To revisit/resume the original experiment, specify both the original prompt file
and original output:

```powershell
python playability_project/scripts/build_dataset.py --device cuda --prompts playability_project/prompts/pilot_prompts_floor_defined.json --output playability_project/data/pilot_dataset.jsonl
```

Omitting a floor description leaves floor structure unspecified. It does not mean
"no floor", guarantee a different floor, or guarantee more unplayable scenes.
This experiment keeps regular-caption generation and changes only floor wording
for 48 matched prompts, with two replacements as noted above. Compare A* label
rates and unique-layout counts after generation before
deciding whether the revised prompt strategy helps.
