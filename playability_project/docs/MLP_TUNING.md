> Historical experiment record. Current prompt threshold is 0.836 and matching predictor timings are complete; see [CURRENT_RESULTS.md](CURRENT_RESULTS.md). The original training results below are retained for provenance.

# Controlled MLP tuning

The original baseline, raw data, and fixed grouped splits are preserved. The
study used validation results for model selection and did not alter the test
split or tune a threshold after seeing test results.

## Search

Twelve configurations compared:

- Hidden layers: 64/16, 128/32, 256/64.
- Learning rates: 0.001 and 0.0003.
- Regularization pairs: dropout 0.2 / decay 0.0001, or dropout 0.4 / decay 0.001.

All used class-weighted BCE, the same 2,346 unique training layouts, a maximum
of 100 epochs, patience 12, and a fixed threshold of 0.5. Screening used seed
6640. The top two validation configurations were checked on seeds 6641 and 6642,
giving 16 fits. All 16 produced validation metrics only, with no test inference.

Selection used mean validation balanced accuracy across three seeds, then mean
unplayable F1 and fewer parameters. The primary test seed was fixed at 6640,
rather than selecting a favorable seed. The selection was saved before the
selected checkpoint received one final test evaluation. Initial baseline test
results were already known, so this is an exploratory comparison, not a fresh
blind benchmark or a statistical significance result.

## Selection

Selected model: **3328 -> 64 -> 16 -> 1**, learning rate **0.0003**, dropout 0.2,
weight decay 0.0001. It has 214,113 parameters versus 868,737 initially.

| Finalist | Settings | Mean validation balanced accuracy | Sample SD |
| --- | --- | ---: | ---: |
| mlp_03 | 64/16, LR .0003, mild regularization | 71.36% | 0.64 percentage points |
| mlp_02 | 64/16, LR .001, strong regularization | 70.53% | 1.68 percentage points |

For the fixed primary seed, validation selected epoch 1 and training stopped
after 13 epochs. Overfitting/generalization remains a limitation.

## Test comparison

| Metric | Initial MLP | Selected smaller MLP | Always playable |
| --- | ---: | ---: | ---: |
| Accuracy | 77.01% | 66.04% | 85.56% |
| Balanced accuracy | 63.09% | 67.46% | 50.00% |
| Unplayable precision | 29.75% | 25.34% | 0% |
| Unplayable recall | 43.52% | 69.44% | 0% |
| Unplayable F1 | 0.3534 | 0.3713 | 0 |
| Macro F1 | 0.6068 | 0.5693 | 0.4611 |
| ROC AUC | 0.6985 | 0.6976 | 0.5000 |

The selected model finds 75/108 unplayable scenes versus 47/108 originally,
but false alarms among 640 playable scenes increase from 111 to 221. This
improves the chosen balanced-accuracy objective, not every metric. ROC AUC
is essentially unchanged; much of the observed benefit is a sensitivity versus
false-alarm tradeoff, not evidence of broadly stronger score ranking.

Keep both results. The next planned architecture is the CNN on these same
fixed splits. Further tuning must use validation data rather than targeting
the observed test mistakes. Class-weighted sigmoid scores remain uncalibrated.

## Run or inspect

```powershell
python playability_project/scripts/tune_mlp.py --device cuda --output-dir playability_project/outputs/mlp_tuning_repeat
```

The study directory must be empty. The plan is saved before training; each run
has its log, checkpoint, validation predictions, and configuration. For manual
validation-only trials, `train_mlp.py` also accepts `--validation-only`,
`--hidden-sizes`, `--learning-rate`, `--dropout`, and `--weight-decay`.

Existing artifacts are under `outputs/mlp_tuning/`:

- `tuning_plan.json`, `screening_results.json`, `stability_results.json`:
  declared search and validation-only comparisons.
- `selection.json`: frozen configuration and primary seed before test inference.
- `selected_model/`: final checkpoint, metrics, held-out predictions, and plots.
- `report.md`, `comparison.png`: detailed results and tradeoff visualization.
- Source snapshots: exact training and tuning implementations for this study.

The original baseline implementation is preserved as
`outputs/mlp_baseline/train_mlp_snapshot.py`; its default configuration also
reproduces the original validation results exactly in the updated trainer.
`train_mlp.ipynb` displays both experiments without retraining by default.

Verified: all 16 fits have no test metrics/predictions, final predictions match
the fixed held-out IDs, the selected checkpoint is copied unchanged from its
validation run, and raw-data and split hashes are unchanged. The test guard was
also checked using deliberately invalid test rows that cannot be encoded.
