# Neural Prediction of Playability in Text-to-Level Mario Levels

CS 6640 Artificial Neural Networks semester project.

**Start here: [project_review.ipynb](playability_project/project_review.ipynb).**
This is the main reviewer notebook: project overview, data/split controls, all
model comparisons, per-class results, confusion matrices, learning curves, and
prompt probability evaluation. Its saved outputs can be viewed on GitHub without
running code. It does not train models or generate scenes.

The eight-page IEEE paper draft is also ready: [PDF preview](playability_project/paper/main.pdf),
[Overleaf upload ZIP](playability_project/paper/overleaf_project.zip), and
[editing instructions](playability_project/paper/README.md). It uses the same
verified comparison results and includes references in the eight-page budget.

## Project

Pretrained MarioDiffusion generates 16x16 Mario scenes from text. Its included A*
agent supplies binary completion labels. Separate tile MLP, tile CNN, and
prompt-only models predict these outcomes; the diffusion model is unchanged.

The comparison includes majority prediction, both original-data MLPs, their
expanded-data counterparts, the CNN, and the prompt model on the **same 748 test
scenes** (640 playable, 108 unplayable). Validation uses the same 750 scenes.

| Model | Accuracy | Balanced accuracy | Unplayable F1 |
| --- | ---: | ---: | ---: |
| Always playable | 85.56% | 50.00% | 0.0000 |
| Expanded tile MLP 64/16 | 73.40% | 77.14% | 0.4721 |
| Tile CNN | 86.10% | 83.41% | 0.6232 |
| Prompt encoder + MLP | 85.56% | 50.00% | 0.0000 |

The expanded training cohort improved both MLPs' balanced accuracy. The CNN
reduces false alarms substantially. The prompt model improves probability log
loss over a constant (0.3844 vs 0.4131), but predicts every test scene playable at
threshold 0.5. These are single-seed exploratory results, not significance claims.
The notebook includes all seven comparison rows and the full interpretation.

## Organization

```text
Final Project/
|-- README.md
|-- MarioDiffusion Clone/         # Unchanged upstream dependency
`-- playability_project/
    |-- project_review.ipynb      # MAIN reviewer entry point
    |-- results/                 # Shareable metrics, predictions, and figures
    |-- scripts/                 # Generation, preparation, training, comparison
    |-- tests/                   # Automated checks
    |-- docs/                    # Detailed experiment notes and report findings
    |-- notebooks/               # Supporting model-specific notebooks
    |-- prompts/                 # Pilot/main/expanded prompt sets and provenance
    |-- data/                    # Local datasets and splits (Git ignored)
    |-- outputs/                 # Local checkpoints and full runs (Git ignored)
    `-- requirements_training.txt
```

## Review and rerun the comparison

The notebook reads the committed `results/comparison.json` and
`results/predictions.csv`, verifies their integrity and common held-out cohort,
and regenerates the tables/plots. Raw data, model weights, CUDA, Java, and the
pretrained encoder are **not required** to rerun this notebook. It uses NumPy,
scikit-learn, Matplotlib, and a Jupyter environment.

```powershell
python -m pip install -r playability_project/requirements_training.txt
python -m pip install notebook
python -m notebook playability_project/project_review.ipynb
```

Run All is safe for review: it updates only comparison figures. Full raw data and
run artifacts are intentionally ignored by Git; a fresh clone can review results
but cannot retrain until those artifacts are supplied or regenerated.

For generation, training, tests, and the full reproduction workflow, see
[the developer guide](playability_project/README.md). Detailed findings are in
[report notes](playability_project/docs/REPORT_NOTES.md); the notebook is the
single main presentation of the comparisons.

## Attribution

MarioDiffusion: [schrum2/MarioDiffusion](https://github.com/schrum2/MarioDiffusion),
imported upstream commit `561c76d4634027fa89ff8c1cfb58a24e8c089197`.
Its original documentation and MIT license remain in `MarioDiffusion Clone/`.
No upstream source or model weights were changed for this project. New predictors
and dataset tooling are separate under `playability_project/`.
