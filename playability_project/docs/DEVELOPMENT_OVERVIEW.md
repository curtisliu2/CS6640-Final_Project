# Development overview

This overview groups the existing project by component. The notebooks contain the model walkthroughs and saved results.

1. **Generation setup.** Use the unchanged MarioDiffusion generator and its A* agent to generate scenes and obtain playability labels. The upstream source and MIT license are retained in `MarioDiffusion Clone/`.

2. **Prompts and datasets.** The [prompts folder](../prompts/) contains the V1, V2, and V3 prompt sets. Dataset scripts handle seeded generation, conflicting labels, fixed splits, and screening extra training scenes against held-out layouts.

3. **Tile MLP.** The [MLP notebook](../notebooks/train_mlp.ipynb) covers prediction from flattened tile inputs, validation-based tuning, and the training-data expansion comparison.

4. **Tile CNN.** The [CNN notebook](../notebooks/train_cnn.ipynb) covers prediction from spatial tile patterns using the shared tile training and evaluation workflow.

5. **Prompt model.** The [prompt notebook](../notebooks/train_prompt.ipynb) covers a frozen text encoder with an MLP classifier. Its current decision threshold is 0.836, selected using validation failure F1; the revision is exploratory because earlier test results had already been reviewed.

6. **Evaluation.** The [comparison notebook](../project_review.ipynb) brings together accuracy, precision, recall, F1, figures, and timing. Model and A* execution times were also compared on the same ten layouts.

7. **Submission cleanup.** Notebook explanations and code were simplified, execution instructions were added to the root README, and paper and presentation files were excluded from the published project history.
