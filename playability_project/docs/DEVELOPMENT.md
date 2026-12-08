# Developer guide

**Current decision rule:** prompt 0.836, tile models 0.50. Current results and complete prediction timings: [CURRENT_RESULTS.md](CURRENT_RESULTS.md).

**Main reviewer entry point: [project_review.ipynb](../project_review.ipynb).**
The [root README](../../README.md) summarizes the project and results. This file
contains development commands; run them from the outer `Final Project` folder.

The IEEE paper package (`../paper/README.md`, local only) contains six pages of content plus one reference page,
editable LaTeX/BibTeX source, and an upload-ready Overleaf ZIP. Tables/figures
come from the same review bundle via `scripts/prepare_paper_assets.py`. Unused
plots and extended tables are written to `paper/supporting/`; the two active
tables remain consistent with the report. Scene illustrations retain their
saved-data provenance in `paper/scene_figure_manifest.json`.

Presentation versions and their status are listed in presentation/README.txt (`../presentation/README.txt`, local only).

## File map

| Location | Purpose |
| --- | --- |
| `scripts/test_pipeline.py` | One prompt -> generated tiles -> A* result |
| `scripts/build_dataset.py` | Resumable generation with prompts and seeds |
| `scripts/prepare_dataset.py` | Conflict quarantine and fixed group splits |
| `scripts/evaluate_expansion.py` | Audit additional data against held-out groups |
| `scripts/prepare_expanded_training.py` | Merge screened additions into training only |
| `scripts/prepare_expansion_prompts.py` | Reproduce the expanded prompt selection |
| `scripts/train_mlp.py`, `scripts/tune_mlp.py` | Tile MLP training and validation-only search |
| `scripts/compare_training_size.py` | Retrain the frozen MLPs on expanded training data |
| `scripts/train_cnn.py` | Tile CNN using the shared tile trainer |
| `scripts/train_prompt.py`, `scripts/predict_prompt.py` | Frozen text encoder + MLP and text-only inference |
| `scripts/compare_models.py` | Verify saved predictions and refresh the reviewer bundle |
| `scripts/package_paper.py` | Package the current paper and only its referenced assets for Overleaf |
| `paper/` | Current report; ancillary exports and older material are in `paper/supporting/` |
| `presentation/` | Latest user deck, generated preview deck, notes, and supporting assets |
| `tests/` | Dataset, weighting, model, and comparison integrity checks |
| `docs/` | Detailed experiment records; start with [REPORT_NOTES.md](REPORT_NOTES.md) |
| `notebooks/` | Supporting MLP/CNN/prompt walkthroughs; main comparison is above |

Scripts were moved from the project root into `scripts/`; update old commands
accordingly. The three model-specific notebooks are preserved in `notebooks/`.
Existing datasets, split assignments, checkpoints, and historical source snapshots
were preserved. Path updates do not retrain or alter the reported experiments.

## Environments

The main review notebook needs only NumPy, scikit-learn, Matplotlib, and Jupyter.
Training additionally needs compatible PyTorch. Runs here used Python 3.10,
PyTorch 2.7.1+cu128 on an RTX 5070, and the versions in
`requirements_training.txt`. This records the tested environment, not a requirement
for GPU review. Upstream PyTorch 2.6.0/CUDA 12.6 failed on this GPU.

Generation needs the upstream Python dependencies, a cached/downloadable model
(default `schrum2/MarioDiffusion-MLM-regular0`), and Java on PATH. The included JAR
was used with OpenJDK 11. CPU generation is supported. The prompt predictor loads
only the frozen MLM encoder and head; it needs no Java or diffusion UNet.

## Common commands

```powershell
# Run checks (no generation or full model training)
python -m unittest discover -s playability_project/tests -p "test_*.py"

# Apply the fixed 0.836 prompt rule without training
python playability_project/scripts/evaluate_prompt_threshold.py

# Benchmark loaded prompt/MLP/CNN predictors and A* on the same ten layouts
python playability_project/scripts/benchmark_models.py

# Refresh comparison exports from the complete local datasets/run artifacts
python playability_project/scripts/compare_models.py

# Smoke test generation + A*
python playability_project/scripts/test_pipeline.py --device cuda

# Prompt-only inference from the existing local checkpoint
python playability_project/scripts/predict_prompt.py "full floor. one enemy. one pipe."
```

The comparison exporter checks matching IDs, labels, layouts, and order for both
held-out cohorts and recomputes the saved classification metrics. It refreshes
only `results/`; it performs no training, threshold tuning, or test-based selection.
The main notebook can then be run without access to `data/` or `outputs/`.

## Reproducing experiments

First generate the sources using the corresponding prompt files, seeds, and model
settings; see [prompt provenance](../prompts/README.md) and
[the expansion plan](../prompts/EXPANSION_1000.md). New generation is stochastic and
A* outcomes can vary: fresh draws are a new dataset, not byte-identical originals.
Exact reproduction of the reported comparison needs the original raw records and
saved splits. Dataset/preparation hashes are recorded in manifests and run plans.

With those raw sources available, the original preparation order is:

```powershell
python playability_project/scripts/prepare_dataset.py
python playability_project/scripts/evaluate_expansion.py
python playability_project/scripts/prepare_expanded_training.py
```

Existing preparation scripts validate preserved derivatives. Consult each
script's `--help` and the detailed [experiment notes](README.md) before
choosing alternative destinations or regenerating fixed splits.

For deliberate repeat training, choose new empty output directories:

```powershell
python playability_project/scripts/train_mlp.py --device cuda --output-dir playability_project/outputs/mlp_repeat
python playability_project/scripts/train_cnn.py --device cuda --output-dir playability_project/outputs/cnn_repeat
python playability_project/scripts/train_prompt.py --device cuda --output-dir playability_project/outputs/prompt_repeat
```

The default MLP command reproduces the **original-data baseline**. The expanded
MLP comparison uses `compare_training_size.py`; see
[MLP_DATA_COMPARISON.md](MLP_DATA_COMPARISON.md). Prompt encoder weights resolve
from a pinned local cache revision; `--encoder-path` can specify a model root
containing `text_encoder/`. Unsupported words and prompts over 100 tokens raise
errors. Saved checkpoints/embeddings are ignored by Git and must be retained
separately if inference or retraining is required.

## Label and evaluation scope

`1` means the included A* agent finished that scene on that run, and `0` means it
reported failure. Missing/invalid completion metrics raise errors. A Java shutdown
exception can follow valid metrics; raw output is retained for inspection.
The saved scene is 16x16; the evaluator uses the bottom 15 rows. Labels are agent
outcomes, not proofs of solvability or measures of prompt adherence.

Conflicting layout labels are quarantined. Whole prompt/layout-connected groups
stay within splits; screened additions enter training only. Tile training
counts each evaluated layout once. Prompt training counts each distinct
generation input once and retains different seeds even when layouts repeat.
This difference is intentional and documented in the main notebook.

Matching prompt/MLP/CNN CPU and GPU timing is complete. See [CURRENT_RESULTS.md](CURRENT_RESULTS.md) for the current threshold, results, and benchmark conditions. The paper includes illustrative saved mistakes; diagnosing agent trajectories remains future work.
