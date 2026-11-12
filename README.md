# Neural Prediction of Playability in Text-to-Level Mario Levels

CS 6640 semester project. Use pretrained MarioDiffusion to generate Mario scenes,
label them with its A* agent, and train separate playability predictors later.

The main prompt set is prepared in `playability_project/prompts/main_prompts.json`:
500 distinct descriptions, 80% floor-unspecified and 20% floor-defined, excluding
the pilot descriptions. The current V2 set increases supported enemy counts,
cannons, blocks, pipe orientations, stairs, and clusters. V1 was stopped after
130 saved scenes; its prompts are archived and its results preserved. V2 completed
all 5,000 scenes: 4,268 playable / 732 unplayable and 3,356 unique layouts.
Two layouts have inconsistent A* labels; see
`playability_project/data/main_dataset_v2_review.md` before preparing training splits.
Selection details and separate generation commands are in
`playability_project/prompts/README.md`.

```text
Final Project/
├── MarioDiffusion Clone/       # Upstream source and datasets; no nested .git
├── playability_project/
│   ├── test_pipeline.py        # Working single-scene generation + A* test
│   ├── build_dataset.py        # Resumable 500-scene pilot dataset builder
│   ├── train_mlp.ipynb         # Markdown-only placeholder
│   ├── train_cnn.ipynb         # Markdown-only placeholder
│   ├── example.json           # Preserved CPU smoke-test result
│   └── README.md              # Pipeline details and evaluator caveats
├── README.md
└── .gitignore
```

The workspace directory remains named `Final Project`. Open this outer folder in
your IDE and run commands here. Keep all new code and generated outputs under
`playability_project/`; treat `MarioDiffusion Clone/` as an upstream dependency.
The MLP and CNN are not implemented yet. The pilot dataset builder is ready:

```powershell
python playability_project/build_dataset.py --device cuda --output playability_project/data/pilot_floor_unspecified.jsonl
```

It reads the active prompts, generates seeds 1-10 per prompt, and saves resumable JSONL
results and an inspection summary under `playability_project/data/`. See the
project README for output formats, failure handling, and a short trial command.
The first CUDA pilot has completed: 500 scenes, 497 playable / 3 unplayable,
134 unique layouts, and no failed attempts. Inspect
`playability_project/data/pilot_report.md` before planning training; this pilot
needs more negative and distinct examples.
The active prompt file now contains 50 floor-unspecified descriptions for a
separate comparison experiment (500 scenes). The original 50 prompts are saved
as `playability_project/prompts/pilot_prompts_floor_defined.json`. See
`playability_project/prompts/README.md` for details. The revised CUDA run is now
complete: 356 playable / 144 unplayable, 382 unique layouts, and no failed
attempts. See `playability_project/data/pilot_floor_unspecified_report.md` for
the baseline comparison and timing caveat.

## Run the existing pipeline

Use the Python environment where you installed the upstream requirements:

```powershell
python playability_project/test_pipeline.py --device cpu
python playability_project/test_pipeline.py --device cpu --save playability_project/data/example.json
```

The checkpoint defaults to `schrum2/MarioDiffusion-MLM-regular0`. First use requires
a Hugging Face download. Java must be on PATH. The script resolves imports, tileset,
and evaluator JAR relative to the clone folder, without editing upstream code.

The output includes a 16x16 tile layout, 13x16x16 one-hot tensor, and binary A*
result. The evaluator uses the bottom 15 rows. A missing completion metric is an
error, not an unplayable label. A headless Java shutdown exception can appear after
valid completion metrics; raw evaluator output is retained.

## RTX 5070 environment

The upstream requirements pin PyTorch 2.6.0 with CUDA 12.6, which failed on the
user's RTX 5070. One compatible upgrade combination is:

```powershell
python -m pip install --upgrade torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python playability_project/test_pipeline.py --device cuda
```

Do not reinstall the upstream requirements after upgrading PyTorch: their pins
would undo the upgrade. CPU inference has been confirmed working. See the official
[PyTorch installation combinations](https://pytorch.org/get-started/previous-versions/).

## Upstream attribution

MarioDiffusion source: https://github.com/schrum2/MarioDiffusion

Imported main-branch commit: `561c76d4634027fa89ff8c1cfb58a24e8c089197`.
The upstream MIT license and original documentation remain inside
`MarioDiffusion Clone/`. Its Git metadata was removed at the user's request;
the upstream files are ordinary files in this project repository.

The outer `Final Project` directory is initialized as a Git repository on `main`.
Its `origin` remote is `https://github.com/curtisliu2/CS6640-Final_Project.git`.
Both the project code and vendored clone belong to this repository; there is no
nested MarioDiffusion Git repository. No initial commit or push has been made.
Generated datasets, model weights, environments, and notebook execution caches
are excluded by `.gitignore`.
