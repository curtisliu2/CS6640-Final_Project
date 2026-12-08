> Historical experiment record. Current prompt threshold is 0.836 and matching predictor timings are complete; see [CURRENT_RESULTS.md](CURRENT_RESULTS.md). The original training results below are retained for provenance.

# First tile MLP baseline

This original run is preserved. Subsequent validation-only tuning and its
sensitivity/false-alarm tradeoff are documented in `MLP_TUNING.md`. The exact
original trainer is archived in `outputs/mlp_baseline/train_mlp_snapshot.py`.

The raw V2 dataset is unchanged. Eight records from two layouts with conflicting
A* outcomes were quarantined, leaving 4,992 records. No labels were changed.

| Split | Scenes | Prompts | Unique layouts | Unplayable |
| --- | ---: | ---: | ---: | ---: |
| Train | 3,494 | 350 | 2,346 | 512 |
| Validation | 750 | 75 | 501 | 109 |
| Test | 748 | 75 | 507 | 108 |

Split seed: 6640. Prompts sharing an evaluated layout are connected transitively;
whole connected groups stay in one split. Checks confirm no prompt, record, or
evaluated-layout overlap. The input retains all 16 rows, while A* uses the bottom 15.

The MLP flattens 13x16x16 one-hot tiles, then uses 256 and 64 hidden units with
ReLU/dropout 0.2 and one output logit. It trained on unique training layouts only
(2,067 playable / 279 unplayable). Adam uses learning rate 0.001, weight decay
0.0001, batches of 64, and class-weighted BCE with pos_weight=279/2067.

Checkpoint selection used validation balanced accuracy, with validation loss
breaking ties. Threshold was fixed at 0.5. Training allowed 100 epochs with
patience 12; epoch 1 was selected, and the run stopped after epoch 13. Test
results were evaluated after checkpoint selection and were not used for tuning.

| Held-out scene metric | MLP | Always playable |
| --- | ---: | ---: |
| Accuracy | 77.01% | 85.56% |
| Balanced accuracy | 63.09% | 50.00% |
| Macro F1 | 0.6068 | 0.4611 |
| Unplayable precision | 0.2975 | 0 |
| Unplayable recall | 0.4352 | 0 |
| Unplayable F1 | 0.3534 | 0 |
| ROC AUC | 0.6985 | 0.5000 |

The MLP detected 47 of 108 unplayable scenes and falsely flagged 111 of 640
playable scenes. On the 507 distinct test layouts, balanced accuracy was 61.31%.
This is a limited first baseline: it learns some minority-class signal but loses
overall accuracy to the majority baseline. Training loss falls while validation
loss rises, consistent with overfitting after the first epoch. Later tuning must
use validation data only; preserve these fixed splits for the CNN and prompt model.

Primary evaluation retains all held-out draws for comparability with the future
prompt model; secondary metrics use distinct layouts. Do not remove repeated
draws when computing per-prompt empirical success rates. Class-weighted sigmoid
scores are not calibrated probabilities. This single run does not establish
statistical significance or a speed advantage over A*.

## Reproduce

Use the same Python environment as the working generator, with compatible
PyTorch (tested: 2.7.1+cu128). Install the additional training dependencies:

```powershell
python -m pip install -r playability_project/requirements_training.txt
python playability_project/scripts/prepare_dataset.py
python playability_project/scripts/train_mlp.py --device cuda --output-dir playability_project/outputs/mlp_repeat
```

Preparation verifies existing fixed artifacts rather than overwriting them.
Training requires an empty run directory. The notebook `train_mlp.ipynb` explains
the experiment and embeds its results; by default it displays saved artifacts
without retraining. Select the same Python environment as its notebook kernel.

## Artifacts

- `data/main_v2_prepared/`: cleaned/quarantined records, fixed split assignments,
  content hashes, and cleaning policy.
- `outputs/mlp_baseline/`: selected checkpoint, configuration, environment
  versions, metrics, predictions, learning curves, confusion matrix, and report.

Generated data and weights remain ignored by Git. This summary, scripts, tests,
and executed notebook are tracked project artifacts.

Raw SHA256: `c92c72d6407221085be3af1710d547f0606b3487328cfc40d79fa93c1055f748`.

Split SHA256: `710331a5e7573ee5c8bbba90bf6cdf02dcc3338eee1c709713631fe7b3ff04b8`.
