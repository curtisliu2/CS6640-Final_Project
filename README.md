# Mario Playability Prediction

CS 6640 research project comparing a tile MLP, tile CNN, and prompt model for
predicting whether MarioDiffusion's A* agent completes a generated scene.

## Model notebooks

- [Tile MLP](playability_project/notebooks/train_mlp.ipynb)
- [Tile CNN](playability_project/notebooks/train_cnn.ipynb)
- [Prompt model](playability_project/notebooks/train_prompt.ipynb)
- [Combined results and comparisons](playability_project/project_review.ipynb)

## Dataset prompts

See [prompts/](playability_project/prompts/) for the descriptions used to generate
the datasets: [V1](playability_project/prompts/main_prompts_v1.json),
[V2](playability_project/prompts/main_prompts.json), and
[V3](playability_project/prompts/main_prompts_v3_1000.json).
**The V2 file is named `main_prompts.json`.**

Notebooks include saved outputs. Generated datasets, checkpoints, paper, and
presentation files stay local and are Git-ignored. The combined-results notebook
can use the committed [results](playability_project/results/) without training.

[Development guide](playability_project/docs/DEVELOPMENT.md) |
[MarioDiffusion source](https://github.com/schrum2/MarioDiffusion)
