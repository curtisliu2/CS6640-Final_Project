# Playability prediction project

## Tile CNN

The first CNN is trained. See `CNN_BASELINE.md` and the executed `train_cnn.ipynb`.
Using the same expanded cohort and held-out records as the MLPs, it achieved
86.10% test accuracy, 83.41% balanced accuracy, and 0.6232 unplayable F1. It
detects 86/108 unplayable scenes with 82 false alarms. Its recall is slightly
lower than the MLPs, but precision and false-alarm behavior improve substantially.

```powershell
python playability_project/train_cnn.py --device cuda --output-dir playability_project/outputs/cnn_repeat
```

One predeclared CNN was trained without a CNN tuning search. The checkpoint is
under `outputs/cnn_baseline/run/`; model settings and exact source snapshots are
under its parent directory. The prompt predictor is also complete; see below.

`REPORT_NOTES.md` records the findings and remaining experiments to carry into
the final project report and presentation, including the expanded-cohort result.

## Prompt-only probability predictor

Open `train_prompt.ipynb` or read `PROMPT_BASELINE.md`. The existing Mario MLM
encoder stays frozen; a separate 64/16 MLP learns empirical success probabilities
from distinct prompt-generation draws. The raw datasets and fixed splits stay
unchanged. Test log loss is 0.3844 versus a constant baseline's 0.4131, but all
test predictions exceed 0.5, giving zero unplayable recall at that threshold.

```powershell
python playability_project/predict_prompt.py "full floor. one enemy. one pipe."
python playability_project/train_prompt.py --device cuda --output-dir playability_project/outputs/prompt_repeat
```

Prediction loads the saved head and cached text encoder without generating a
level or running A*. Training artifacts are in `outputs/prompt_baseline/`;
the notebook loads those saved results by default. The tokenizer accepts the
generator's caption vocabulary. Use `--encoder-path` for a local model root if
the pinned revision is unavailable in the Hugging Face cache.

## Larger-cohort MLP comparison

The screened expansion has been merged into a separate training derivative and
both frozen MLP configurations retrained. See `MLP_DATA_COMPARISON.md` and the
executed notebook. Validation/test records remain exactly unchanged.

Unique training layouts grow from 2,346 to 9,274. The smaller MLP's held-out
accuracy improves from 66.04% to 73.40%, balanced accuracy from 67.46% to 77.14%,
and unplayable recall from 69.44% to 82.41%. The original larger MLP also improves
balanced accuracy but loses overall accuracy. False alarms remain substantial.

```powershell
python playability_project/prepare_expanded_training.py
python playability_project/compare_training_size.py --device cuda
```

These commands protect existing artifacts by requiring empty output directories.
Use the alternative paths in `MLP_DATA_COMPARISON.md` for repeat runs. The
subsequent CNN experiment is described above; the prompt model is described below.

## Larger dataset expansion

The 10,000-scene run and dataset audit are complete. See `EXPANSION_EVALUATION.md`:
8,242 scenes were playable, 1,758 unplayable, with 7,950 unique full grids. After
screening, the additions could grow tile training to 9,274 distinct evaluated
layouts while preserving the fixed held-out sets. The subsequent merge and
retraining are documented above; row-level eligibility remains in
`data/main_v3_evaluation/`.

The separate V1-based 1,000-prompt experiment is defined in
`prompts/main_prompts_v3_1000.json`. See `prompts/EXPANSION_1000.md` for generation
and provenance. It retains V1's 500 prompts and adds 500 supported structural
combinations/descriptions. Its 10,000-scene target is saved to
`data/main_dataset_v3_10000.jsonl` using the existing builder.

This raw expansion must not be added wholesale to training: 40 inherited prompts
match held-out content, and layout/group screening excludes additional records.
Use the audit's eligibility decisions. Existing data and splits stay fixed.

## MLP tuning

The controlled validation-only tuning study is complete; see `MLP_TUNING.md`.
It compared 12 settings, checked two finalists on three seeds, and tested only
the frozen selected primary-seed checkpoint. The 64/16 model with LR 0.0003
improved test balanced accuracy to 67.46% and unplayable recall to 69.44%, but
accuracy fell to 66.04% and false alarms increased. Both the original baseline
and selected model are preserved; the notebook displays both.

```powershell
python playability_project/tune_mlp.py --device cuda --output-dir playability_project/outputs/mlp_tuning_repeat
```

## Cleaned splits and tile MLP

The first MLP baseline is trained. See `MLP_BASELINE.md` for the policy, fixed
splits, held-out metrics, and limitations. Open `train_mlp.ipynb` for an executed
walkthrough; it loads saved results by default and does not automatically retrain.

```powershell
python playability_project/prepare_dataset.py
python playability_project/train_mlp.py --device cuda --output-dir playability_project/outputs/mlp_repeat
```

Preparation preserves the raw V2 JSONL and quarantines eight conflicting-label
records. Connected prompt/layout groups are assigned to fixed splits: 3,494
train / 750 validation / 748 test scenes. Training uses 2,346 unique training
layouts; evaluation reports both all draws and unique layouts. No prompt or
evaluated layout crosses splits. The CNN is now trained; the prompt model is future work.

The baseline test accuracy is 77.01%, balanced accuracy 63.09%, and unplayable
recall 43.52%. Always predicting playable gets 85.56% accuracy but zero unplayable
recall. Treat this as an initial limited baseline and tune only on validation.

Additional training packages are listed in `requirements_training.txt`; use the
same compatible PyTorch environment as the generator. Fixed-split tests run
without PyTorch; the MLP encoding/gradient test requires the training environment:

```powershell
python -m unittest discover -s playability_project -p test_prepare_dataset.py -v
python -m unittest discover -s playability_project -p test_mlp.py -v
```

## Main prompt set

`prompts/main_prompts.json` V2 is ready: 500 distinct prompts, with 400 leaving floor
structure unspecified and 100 covering explicit floor/gap patterns. Selection
excludes both pilot sets and repeated non-floor clause sets. See
`prompts/README.md` and `prompts/main_prompts_selection.json` for provenance.
V2 deliberately increases cannons, question blocks, unusual pipe orientations,
stairs, clusters, towers, and enemy-count variety; see `prompts/main_prompt_coverage.md`.

V1 generation was stopped after 130 saved scenes. Its prompts are archived as
`prompts/main_prompts_v1.json`; its existing output remains `data/main_dataset.jsonl`.
V2 completed all 5,000 scenes: 4,268 playable / 732 unplayable, 3,356 unique
layouts, and no failed attempts. Two layouts (eight records) have conflicting
A* outcomes. See `data/main_dataset_v2_review.md` for the review and split advice.
To resume or reproduce V2 in a separate output:

```powershell
python playability_project/build_dataset.py --device cuda --prompts playability_project/prompts/main_prompts.json --output playability_project/data/main_dataset_v2.jsonl
```

## Build the pilot dataset

The active prompt file now contains 50 floor-unspecified prompts. The original
50 prompts and completed pilot are preserved. For the revised experiment, use:

```powershell
python playability_project/build_dataset.py --device cuda --output playability_project/data/pilot_floor_unspecified.jsonl
```

See `prompts/README.md` for the exact changes and baseline comparison commands.
The revised 500-scene CUDA run completed with 356 playable, 144 unplayable,
382 unique layouts, and no failed attempts. Its comparison report is
`data/pilot_floor_unspecified_report.md`; a paired visual inspection sheet is
`data/pilot_floor_unspecified_preview.png`. One recorded elapsed interval is an
extreme outlier, so use the report's timing caveat rather than summed durations.
The commands below describe the original 50-prompt experiment; use
`--prompts playability_project/prompts/pilot_prompts_floor_defined.json` with
its original output path when revisiting it.

From the outer `Final Project` directory:

```powershell
python playability_project/build_dataset.py --device cuda --max-scenes 3
python playability_project/build_dataset.py --device cuda
```

The first command attempts three scenes. The second resumes and finishes the
50 prompts x seeds 1-10 experiment, loading the model once per invocation. Use
`--device cpu` instead if needed, with a separate `--output` path when switching
devices. Run only one builder process per output file.

Default outputs are under `playability_project/data/`:

- `pilot_dataset.jsonl`: one successful scene per line, containing prompt ID,
  original prompt, seed, full 16x16 tile IDs, A* label, raw A* output, settings,
  actual device, timestamp, layout hash, and total generation/evaluation time.
  One-hot tiles can be reconstructed from IDs without storing redundant arrays.
- `pilot_dataset.manifest.json`: frozen prompts, seeds, and generation settings.
  Changing these requires a different output path so experiments cannot mix.
- `pilot_dataset.errors.jsonl`: failed attempts, without binary labels. Created
  only if an attempt fails. Reruns retry failures and skip successful pairs.
- `pilot_dataset.summary.json`: label balance overall and per prompt, duplicate
  layouts, conflicting labels for identical layouts, and unresolved failures.

Results are appended, flushed, and synced after each scene. Ctrl+C preserves
completed scenes; rerun the same command to resume. Invalid/truncated JSONL is
reported with a line number rather than silently discarded. Repair a damaged
final record before resuming after an abrupt power loss. Keep your original
file as a backup when repairing it. Model-loading failures stop before attempts.
CUDA failures stop after recording the failed attempt; other scene failures
are recorded and the builder continues. `elapsed_seconds` includes generation
and A*, excludes model loading, and is not a separate predictor timing benchmark.

The builder reuses `load_pipeline()` and `generate_and_evaluate()` from
`test_pipeline.py`; the smoke test's original command still works. It supports
regular-caption generation only. Caption variants remain future work; tile
MLP/CNN training is implemented separately.

The first CUDA pilot completed all 500 scenes: 497 playable, 3 unplayable, and
134 unique layouts (366 duplicate records beyond first occurrences). No attempts
failed. See `data/pilot_report.md`, `data/pilot_dataset.summary.json`, and
`data/pilot_preview.png` for inspection results. The extreme class imbalance and
duplication need to be addressed before training useful predictors. No splits or
training models have been created.

Run the persistence/resume checks without PyTorch:

```powershell
python -m unittest discover -s playability_project -p test_build_dataset.py -v
```

## Single-scene test

Run from the outer `Final Project` directory using the Python environment where
you installed the upstream requirements. Upstream code lives in the sibling
`MarioDiffusion Clone/` directory:

```powershell
python playability_project/test_pipeline.py --device cpu
python playability_project/test_pipeline.py --device cpu --prompt "full floor. one enemy. one pipe." --save playability_project/data/example.json
```

The default checkpoint is `schrum2/MarioDiffusion-MLM-regular0`, the model named
in the upstream README. The first run needs internet access to download pretrained
files from Hugging Face. `--model-path` also accepts a local checkpoint directory
containing `unet/`, `scheduler/`, `text_encoder/`, and the associated configuration
and tokenizer files. A cloned repository and installed requirements alone do not
provide pretrained weights. No weight files were found in this checkout.

The script adds no training code and changes no original repository files.

## Existing code reused

| Step | Existing file and function | Role |
| --- | --- | --- |
| Load | `models/pipeline_loader.py:get_pipeline` | Selects and loads the saved pipeline from a local directory or Hub ID. |
| Generate | `models/text_diffusion_pipeline.py:TextConditionalDDPMPipeline.__call__` | Receives `caption=prompt`, produces `.images` of shape `(1, 13, 16, 16)` with `output_type="tensor"`. These are tile probabilities, not rendered images. |
| Decode tiles | `level_dataset.py:convert_to_level_format` | Takes argmax over the tile channels, producing a NumPy integer array `(1, 16, 16)`. |
| Tile alphabet | `captions/util.py:extract_tileset` and `datasets/smb.json` | Builds the same sorted tile-ID-to-character mapping used upstream. |
| ASCII conversion | `util/sampler.py:scene_to_ascii` | Converts tile IDs into the ASCII rows the simulator expects. |
| Evaluate | `util/sampler.py:CustomSimulator.astar` | Invokes `java -jar NESMarioEval.jar astar <temporary level> norender`. |

`text_to_level_diffusion.py:InteractiveLevelGeneration.generate_image` demonstrates
the existing generation/decode path, but also prompts for input and renders images.
This script calls its underlying functions directly. `SampleOutput.run_astar` is
another wrapper around the same simulator. `evaluate_solvability.py` calls
`util/metrics.py:astar_metrics` for batch evaluation; we use its underlying
simulator here to avoid writing batch result files for a single example.

`generate_and_evaluate(...)` returns a dictionary with `prompt`, `level` (NumPy
`16x16` IDs), `one_hot` (CPU float tensor `13x16x16`), `playable` (integer 0 or 1),
and `astar_output`. Hard one-hot data is constructed from the decoded IDs using
PyTorch's `one_hot`; the diffusion probabilities themselves are not one-hot.
The MLP can flatten the one-hot tensor to 3328 entries; the CNN can use it directly.
Optional JSON saves IDs, prompt, label, raw evaluator output, and run metadata.

## Label definition and evaluator behavior

`playable = int(beaten)` from the Java output: 1 means the included A* agent
finished this scene on this run; 0 means it reported failure. This is an agent
outcome, not a mathematical proof of solvability or an assessment of prompt
adherence. Missing or invalid `beaten` output raises an error instead of becoming 0.

The generator uses 16 rows, but `CustomSimulator.__init__` removes leading rows
until only 15 remain. `astar_metrics` already calls `scene_to_ascii(..., True)`
to do the same thing. We explicitly pass the bottom 15 rows and preserve the full
16x16 training input. Therefore, changes confined to the discarded top row cannot
affect this evaluator's label.

During a direct Java smoke test here, `NESMarioEval.jar` reported `beaten:true`
for a synthetic flat-floor scene, then threw a `NullPointerException` in
`MarioGame.closeWindow` in headless mode. The existing simulator combines stdout
and stderr and does not check the process exit code. This script preserves that
output and accepts an explicit completion metric even if the later shutdown
exception appears. Inspect the printed/saved raw output when debugging.

## Runtime requirements and verification limits

- Upstream developed with Python 3.10. Dependencies include PyTorch, diffusers,
  transformers, and mario-gpt; the reused sampler imports mario-gpt even though
  this script uses the repository's own Java evaluator.
- Java must be on PATH. The included NES JAR ran with the installed OpenJDK 11.0.12.
- CUDA is optional in this script: it selects CUDA when available, otherwise CPU.
  Use `--device cpu` to force CPU. Generation on CPU can be slow. The upstream
  requirements pin PyTorch 2.6.0 with CUDA 12.6 wheels; GPU inference needs a
  compatible NVIDIA setup. The pilot completed on the RTX 5070 using
  PyTorch 2.7.1+cu128.
- The shell's `python` points to an inaccessible Windows Store alias, and `py`
  points to an inaccessible Store installation. Working Python 3.10 executables
  were found at `C:\CS6640\.venv\Scripts\python.exe` and
  `C:\Users\curti\AppData\Local\Programs\Python\Python310\python.exe`, but
  neither had `torch` installed. Select the interpreter where requirements were
  installed in your IDE or invoke its full executable path.
- The user subsequently confirmed successful end-to-end generation and A*
  evaluation on CPU. Their RTX 5070 failed with the upstream PyTorch 2.6.0 build;
  GPU execution requires a Blackwell-capable PyTorch build (such as 2.7.1 with
  CUDA 12.8). See the root README for installation commands.
