# One-scene playability pipeline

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
regular-caption generation only. Caption variants and training remain future work.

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
