# V3 expansion evaluation

This report records the dataset audit before merging. Subsequent training-only
preparation and the larger-cohort MLP experiment are complete; see
`MLP_DATA_COMPARISON.md`. The original audit artifacts remain unchanged.

The V1-based expansion completed all 10,000 scenes (1,000 prompts x 10 seeds),
with no recorded failed attempts. Record shape, tile IDs, prompt provenance,
generation settings, layout hashes, and labels matching raw A* results passed
the independent audit.

| Measure | Result |
| --- | ---: |
| Playable | 8,242 (82.42%) |
| Unplayable | 1,758 (17.58%) |
| Unique full 16x16 layouts | 7,950 |
| Unique evaluated 15x16 layouts | 7,949 |
| Duplicate full-grid records | 2,050 |
| Conflicting evaluated layouts | 3 (10 records) |

One pair differs only in the discarded top row. Training eligibility uses the
15 rows actually evaluated by A*, so that pair cannot bypass duplicate checks.

## Which prompt groups produced failures?

| Group | Scenes | Unplayable | Rate |
| --- | ---: | ---: | ---: |
| Retained V1 | 5,000 | 944 | 18.88% |
| Sparse support | 750 | 232 | 30.93% |
| Unused source captions | 1,500 | 315 | 21.00% |
| Mixed structures | 1,000 | 113 | 11.30% |
| Ceiling obstacles | 750 | 72 | 9.60% |
| Obstacle routes | 1,000 | 82 | 8.20% |

The expansion supplies more negative examples in absolute terms, but more
objects do not automatically make generated scenes harder. Sparse support
produced the highest observed failure rate. These are descriptive category
results, not causal effects of individual features or guarantees of adherence.

## Protecting the fixed held-out data

The existing validation set (750 scenes) and test set (748 scenes) are unchanged.

- 40 inherited prompts match held-out content after floor wording and clause
  order are ignored: 400 expansion records.
- 259 records directly share evaluated layouts with held-out scenes. This
  overlaps the first category and is not an additional disjoint exclusion count.
- Conservatively following connected prompt/layout groups blocks 89 prompts,
  or 890 records in total.
- Checking the remaining additions jointly with original training data finds
  three conflicting-label layout groups; 10 more expansion records are excluded.
- **9,100 expansion records** remain eligible, containing **7,361 distinct
  evaluated layouts**. Of these, **6,928 layouts are new to original training**,
  including **1,057 unplayable layouts**.

This conservative policy excludes entire connected expansion groups when any
member touches held-out content/layouts. The original training records are not
changed by this audit. No new split assignments, training merge, or neural-model
evaluation has been performed.

## Prospective larger training cohort

| Distinct training layouts | Original | With eligible additions |
| --- | ---: | ---: |
| Playable | 2,067 | 7,938 |
| Unplayable | 279 | 1,336 |
| Total | 2,346 | 9,274 |

That is nearly four times as many distinct training layouts. It supports a
larger-data experiment but does not establish improved MLP accuracy. The next
controlled comparison is retraining a frozen model configuration on this safe
cohort, using the same validation/test sets. Keep tuning decisions on validation.

Retain repeated draws for prompt-rate estimates; deduplicate only as a declared
tile-training policy. The raw 10,000 records are not all eligible training data.

## Review artifacts

`data/main_v3_evaluation/` contains:

- `audit.json`: independent counts, conflicts, and training-screen statistics.
- `training_eligibility.csv`: one row per scene, with exclusion/overlap flags.
- `eligible_expansion_ids.json`: source record IDs allowed by this screening.
- `report.md`: full audit findings and limits.
- `overview.png`: prompt-group failure rates and prospective training growth.
- `scene_preview.png` and `preview_records.json`: eight eligible examples.

The images were rendered using the existing upstream renderer and visually
inspected. They illustrate playable/unplayable outcomes in several categories;
they are not a statistical prompt-adherence assessment. A* outcomes still refer
to its agent and runtime, rather than mathematical proofs of solvability.

To reproduce the audit into a new directory:

```powershell
python playability_project/scripts/evaluate_expansion.py --output-dir playability_project/data/main_v3_evaluation_repeat
```

The existing audit directory is never overwritten. Raw data, fixed splits,
older datasets, and model checkpoints remain unchanged.
