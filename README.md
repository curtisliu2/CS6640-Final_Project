# Mario Playability Prediction

**Curtis Liu | CS 6640 Final Project**

This research project compares a tile MLP, tile CNN, and prompt model for
predicting whether MarioDiffusion's A* agent completes a generated Mario scene.

## Notebooks

- [Tile MLP](playability_project/notebooks/train_mlp.ipynb): baseline, tuning, and training-data expansion.
- [Tile CNN](playability_project/notebooks/train_cnn.ipynb): prediction from spatial tile patterns.
- [Prompt model](playability_project/notebooks/train_prompt.ipynb): frozen text encoder with an MLP head.
- [Model comparison](playability_project/project_review.ipynb): evaluation metrics, figures, and timing.

## Dataset prompts

The [prompts folder](playability_project/prompts/) contains the descriptions used
to generate the datasets: [V1](playability_project/prompts/main_prompts_v1.json),
[V2](playability_project/prompts/main_prompts.json), and
[V3](playability_project/prompts/main_prompts_v3_1000.json).
The V2 file is named `main_prompts.json`.

## Dependencies

- Python 3.10.
- NumPy, pandas, scikit-learn, and Matplotlib, pinned in
  [requirements_training.txt](playability_project/requirements_training.txt).
- Jupyter Notebook and IPython kernel support (`notebook`, `ipykernel`).
- PyTorch 2.7.1 for model architecture cells and training. GPU experiments used
  CUDA 12.8 on an RTX 5070.

Scene generation additionally needs Java 11 and the upstream MarioDiffusion
dependencies and pretrained checkpoint; retain the project's PyTorch version
when adding those dependencies. See the
[MarioDiffusion setup](https://github.com/schrum2/MarioDiffusion#readme).

## Setup and execution

Run these commands from the repository root in **Windows PowerShell**:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r playability_project/requirements_training.txt notebook ipykernel
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m ipykernel install --user --name mario-playability --display-name "Mario Playability"
.\.venv\Scripts\python.exe -m notebook
```

The setup installs CPU PyTorch. For GPU execution, replace that installation
command with the CUDA 12.8 option from the
[PyTorch 2.7.1 instructions](https://pytorch.org/get-started/previous-versions/).

1. Open a notebook and select the **Mario Playability** kernel.
2. Start with `playability_project/project_review.ipynb` and choose **Run All**.
3. The individual model notebooks also require the prepared datasets and run
   files in their specified `data/` and `outputs/` directories.
4. Training is disabled by default (`RUN_TRAINING = False`). To repeat MLP/CNN
   training, choose a new empty output directory before setting it to `True`.

## Source project

Generation and agent evaluation use
[MarioDiffusion](https://github.com/schrum2/MarioDiffusion). Its pretrained
generator is unchanged; this project adds the playability predictors and
evaluation workflow.
