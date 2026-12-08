> Historical experiment record. Current prompt threshold is 0.836 and matching predictor timings are complete; see [CURRENT_RESULTS.md](CURRENT_RESULTS.md). The original training results below are retained for provenance.

# Frozen prompt encoder + MLP baseline

This predictor takes only a text prompt. It estimates A* success for a draw from
the fixed generator/settings used in this dataset; it cannot know which random
layout a future seed will produce. No scene generation or A* run is needed at
prediction time. This completes the third core predictor alongside the tile MLP
and tile CNN.

## Reused code and architecture

`train_prompt.py` loads **only** `TransformerModel.from_pretrained` from
`MarioDiffusion Clone/models/text_model.py`, with the existing
`encode_token_captions` and tokenizer. The cached encoder is
`schrum2/MarioDiffusion-MLM-regular0`, revision
`21b0f3e1897322d426a3d9bacea166c06a8fddf4`. No new model download was needed.
The diffusion UNet is never loaded. The encoder stays frozen in evaluation mode;
MarioDiffusion source files and pretrained weights remain unchanged.

Mean pooling excludes PAD output positions and normalizes the resulting
128-dimensional vector. The upstream transformer itself retains its existing
padding behavior (it does not use a padding attention mask). The trainable head
is 128 -> 64 -> 16 -> 1, with ReLU and dropout 0.2, **9,313 parameters**.
The tokenizer supports the generator's caption vocabulary, not arbitrary natural
language; unknown words and prompts exceeding 100 tokens raise errors.

This is a domain-pretrained representation from the generator, not an independent
generic language model. Its caption pretraining is reused; it receives no new
playability training and no seed or tile information as prediction inputs.

## Training protocol

The frozen expanded-data split is reused. The 12,594 training records contain
620 repeated prompt/seed/model-setting inputs under different record IDs.
Counting each such draw once leaves **11,974 distinct draws across 1,199 exact
prompt texts**. Duplicate inputs must agree on layout and label, otherwise the
script stops. Different seeds remain separate draws even when their layouts match.
The audit saves every alias in `prompt_draw_audit.json`.

Each training text has an empirical playable fraction and a draw count. BCE with
these fractional targets, weighted by draw count, is exactly equivalent to
unweighted BCE over the individual unique binary draws. No class weights are
used: this model's primary objective is estimating probabilities. The tile
classifiers instead used class weighting to emphasize minority detection.

The 750 validation and 748 test scenes, their labels, and their order are unchanged.
Train/validation/test exact prompt texts are disjoint. Existing preparation also
keeps evaluated layouts disjoint. Frozen embeddings may be computed for all texts;
held-out labels do not affect embeddings or training targets. The test predictions
are computed only after selecting a checkpoint by validation scene log loss.

One predeclared run: seed 6640, Adam, learning rate 0.001, weight decay 0.0001,
full batch over training texts, maximum 200 epochs, patience 20, threshold 0.5.
The best validation checkpoint was **epoch 200**, also the epoch limit. Validation
loss was still improving; this baseline does not establish convergence. There was
no threshold search, hyperparameter search, or test-guided extension.

## Results on the fixed test scenes

| Metric | Constant training-rate baseline | Prompt encoder + MLP |
| --- | ---: | ---: |
| Binary log loss (lower is better) | 0.4131 | **0.3844** |
| Brier score (lower is better) | 0.1236 | **0.1171** |
| Mean absolute error vs observed prompt rate | 0.1860 | **0.1650** |
| RMSE vs observed prompt rate | 0.2196 | **0.2044** |
| Scene ROC AUC | 0.5000 | **0.7068** |
| Accuracy at 0.5 | 85.56% | 85.56% |
| Balanced accuracy at 0.5 | 50.00% | 50.00% |
| Unplayable recall / F1 at 0.5 | 0 / 0 | 0 / 0 |

Confusion matrix, true rows / predicted columns, order unplayable then playable:
`[[0, 108], [0, 640]]`. Every test probability exceeds 0.5. The predictor improves
probability estimates over a constant but is ineffective as a failure detector at
that threshold. Its accuracy must not be presented as outperforming majority.
The CNN achieves 83.41% balanced accuracy and 0.6232 unplayable F1 using the actual
tiles; these models have different information available and different objectives.

Prompt-rate errors average over 75 test texts, usually ten draws each (a few draws
were quarantined). These empirical rates are noisy estimates, not exact success
probabilities. Brier score and the calibration plot provide checks, not a guarantee
of calibration. Results are a single-seed exploratory comparison on a previously
reported test cohort; they do not establish statistical significance or behavior
under new generator settings. Cleaning changes the sampled distribution, so the
estimated probability is conditional on the retained dataset policy as well.

## Running and inspecting

From the project root, using the Python environment with the project packages:

```powershell
python playability_project/scripts/train_prompt.py --device cuda
python playability_project/scripts/predict_prompt.py "full floor. one enemy. one pipe."
python -m unittest discover -s playability_project/tests -p test_prompt.py
```

Training refuses to overwrite a nonempty output directory. For another explicitly
planned experiment, pass a new `--output-dir`. The encoder is resolved from the
local Hugging Face cache at the pinned revision; alternatively use `--encoder-path`
with a local Mario model root containing `text_encoder/`. Inference verifies its
encoder file/code hashes against the saved checkpoint. CUDA is optional. Java is
not needed for this predictor. Existing upstream packages provide transformers,
huggingface-hub and safetensors; the head uses the training requirements.

`outputs/prompt_baseline/` contains the pre-training plan, alias audit, cached
embeddings/encoder hashes, checkpoint, source snapshot, training history,
validation/test scene and prompt predictions, metrics, and plots. It is ignored
by Git along with other run artifacts. `train_prompt.ipynb` loads saved results by
default and is the shareable executed notebook. Speed benchmarking and consolidated
model comparison remain separate next steps.
