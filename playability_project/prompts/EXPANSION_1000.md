# V1-based 1,000-prompt expansion

Generation and the dataset audit are complete: 10,000 scenes, 8,242 playable /
1,758 unplayable, and 7,950 unique full grids. See
`../EXPANSION_EVALUATION.md` for training eligibility and category outcomes.

Prompt file: `main_prompts_v3_1000.json`. It contains 1,000 distinct texts and
distinct non-floor clause sets, for 10 seeds each (10,000 scene attempts).

| Origin / category | Prompts |
| --- | ---: |
| Original V1 prompts, unchanged | 500 |
| Previously unused source captions with floor phrases removed | 150 |
| Sparse support with enemies, blocks, optional coins/platforms | 75 |
| Enemy/obstacle routes with hazards and structures | 100 |
| Ceilings combined with enemies, obstacles, and structures | 75 |
| Mixed stairs, towers, platforms, pipes, and block clusters | 100 |
| **Total** | **1,000** |

The original V1 IDs `m001`-`m500` are retained. Additions use `m3_0501`-`m3_1000`.
The additions omit floor descriptions, making 900 floor-unspecified and 100
floor-defined prompts overall. Their quantity phrases vary enemies, question
blocks, loose blocks, cannons, pipe orientation, platforms, stairs, and clusters.
All individual clauses occur in upstream regular training captions; 350 new
combinations are constructed from these clauses. There is at most one count per
topic, with no invented enemy species, tile types, or positional commands.

These categories broaden coverage and encourage varied challenges, but they
are not playability labels. Omitting floor wording does not demand no floor,
and recombining familiar phrases does not guarantee that the generator follows
every requested feature. A* must determine outcomes. Inspect the actual failure
types later so the negative class is not dominated by trivial missing ground.

## Generation

Run from the outer project directory:

```powershell
python playability_project/scripts/build_dataset.py --device cuda --prompts playability_project/prompts/main_prompts_v3_1000.json --seeds-per-prompt 10 --output playability_project/data/main_dataset_v3_10000.jsonl
```

This reuses the existing generation/A* code, loading the same pretrained regular
checkpoint once, with 30 steps, guidance 7.5, and seeds 1-10. It appends successful
scenes incrementally and resumes completed pairs. Original datasets and prompts
are not overwritten. Retaining V1 with its original seeds deliberately repeats
some earlier scenes; this is a comparable expanded experiment, not a promise of
10,000 previously unseen layouts.

`main_prompts_v3_1000_selection.json` records source hashes, seed 6643, provenance,
the supported phrase pools, category counts, and held-out overlap flags.
`prepare_expansion_prompts.py` reconstructs selection and refuses to overwrite
existing prompt files.

## Protect the existing test set

Do not merge this raw expansion directly into the classifier training set.

- 40 retained V1 prompts have content matching existing held-out prompts after
  floor clauses and clause order are ignored. Their IDs are listed in the
  selection metadata and those records must stay outside training.
- None of the 500 added prompts matches any previous V1/V2/pilot content signature.
- Every generated layout still needs screening against existing held-out layouts;
  new text does not guarantee new geometry. The selection metadata stores hashes
  of the 1,008 protected evaluated layouts and the fixed split hash.
- Resolve duplicate/conflicting labels across datasets before assembling an
  expanded training cohort. Preserve the fixed validation/test records.

The selection metadata is a frozen pre-generation snapshot. Post-generation
screening is now recorded in `data/main_v3_evaluation/`: 9,100 source records
remain eligible after held-out and conflicting-label exclusions. Use those
eligibility artifacts rather than merging all 10,000 records. No new training,
model selection, or split reassignment is part of the dataset audit.
