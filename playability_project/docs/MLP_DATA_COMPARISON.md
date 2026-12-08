> Historical experiment record. Current prompt threshold is 0.836 and matching predictor timings are complete; see [CURRENT_RESULTS.md](CURRENT_RESULTS.md). The original training results below are retained for provenance.

# MLP comparison with the larger training cohort

The subsequent CNN baseline is complete; see `CNN_BASELINE.md`. The figures
below preserve the results and scope of the earlier MLP-only comparison.

The screened V3 additions have now been merged into a separate prepared training
cohort. Both original MLP configurations were retrained from scratch. Earlier
datasets, models, and raw files are preserved.

## Data control

| Split | Previous scenes | Larger-cohort scenes | Unique layouts now |
| --- | ---: | ---: | ---: |
| Train | 3,494 | 12,594 | 9,274 |
| Validation | 750 | 750 | 501 |
| Test | 748 | 748 | 507 |

Validation/test IDs, record values, labels, and order are **exactly unchanged**.
The new training inputs are screened against held-out prompt content and layout
groups. Training deduplicates its own evaluated layouts, increasing from 2,346
to 9,274. Unique training labels are 7,938 playable / 1,336 unplayable, versus
2,067 / 279 originally.

The prepared derivative contains 14,092 records including the unchanged held-out
sets; 908 excluded/ambiguous records are preserved separately. No source record
was relabeled or edited.

## Frozen protocol

Both runs use seed 6640, their previous architecture, learning rate, dropout,
weight decay, batch size, 100-epoch cap, patience 12, and threshold 0.5. Validation
balanced accuracy selects the epoch, with validation BCE breaking ties. No new
hyperparameter or threshold tuning was done.

- Original: 256/64 hidden layers, learning rate 0.001, dropout 0.2, decay 0.0001.
- Previously selected smaller model: 64/16, learning rate 0.0003, dropout 0.2,
  decay 0.0001.

The class-weight rule is unchanged; its training-derived coefficient changes
from 0.134978 to 0.168304 because the class counts changed. Both configurations
were declared before fitting and evaluated once each after validation checkpoint
selection. Neither was chosen or retuned using these test outcomes.

## Same held-out test set

| Model / unique training layouts | Accuracy | Balanced accuracy | Unplayable recall | Unplayable F1 | ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| 256/64, 2,346 | 77.01% | 63.09% | 43.52% | 0.3534 | 0.6985 |
| 256/64, 9,274 | 69.52% | 75.26% | 83.33% | 0.4412 | 0.8167 |
| 64/16, 2,346 | 66.04% | 67.46% | 69.44% | 0.3713 | 0.6976 |
| 64/16, 9,274 | 73.40% | 77.14% | 82.41% | 0.4721 | 0.8133 |

The majority baseline remains 85.56% accuracy, 50% balanced accuracy, and zero
recall for unplayable scenes.

The larger-data smaller MLP detects **89 of 108** unplayable scenes, with 180
false alarms among 640 playable scenes. Its previous run detected 75 with 221
false alarms. Its unplayable precision improves from 25.34% to 33.09% but remains
limited. On the 507 unique test layouts its balanced accuracy is 73.53%.

The larger-data original MLP detects 90/108 unplayable scenes, with 210 false
alarms. It improves balanced accuracy and ranking, but overall accuracy declines
because its false alarms increase from 111.

Validation selects epoch 10 for the original and epoch 12 for the smaller MLP,
instead of epoch 1 previously. The runs stop after 22 and 24 epochs respectively.

## Interpretation

The expanded cohort helps balanced accuracy and ranking for both models on this
held-out set, with broader improvements for the smaller model. Remaining false
alarms mean neither is a strong replacement for A* yet.

This is one seed per model on an already-used test set. The added cohort changes
structural composition as well as size; equal epoch limits also provide more
optimizer steps with the larger dataset. Thus this is not an isolated causal
estimate of sample size alone, a statistical-significance result, or a speed
benchmark. Sigmoid scores remain uncalibrated.

No CNN or prompt model was trained. The next architecture comparison can reuse
this same expanded training cohort and unchanged held-out sets. Any further
configuration choices must use validation data.

## Reproduce and inspect

```powershell
python playability_project/scripts/prepare_expanded_training.py --output-dir playability_project/data/main_v3_training_prepared_repeat
python playability_project/scripts/compare_training_size.py --prepared-dir playability_project/data/main_v3_training_prepared_repeat --output-dir playability_project/outputs/mlp_data_comparison_repeat --device cuda
```

New output directories must be empty. Preparation requires the existing V3 audit
and original prepared cohort; comparison reads the previous saved configurations.

- `data/main_v3_training_prepared/`: clean/excluded records, assignments, hashes,
  and provenance for both raw sources.
- `outputs/mlp_data_comparison/comparison_plan.json`: frozen configurations and
  exact held-out record hashes, written before fitting.
- `outputs/mlp_data_comparison/comparison.json`: paired previous/new metrics.
- `original_architecture/` and `selected_architecture/` under that run directory:
  checkpoints, configs, histories, predictions, and figures.
- `overview.png` and `report.md`: visual and detailed comparisons.
- `train_mlp.ipynb`: executed walkthrough with the larger-cohort results embedded.

Verified: no prompt/layout leakage, exact held-out preservation, unchanged raw
and original split hashes, configuration agreement with the plan, checkpoints
matching selected epochs, and prediction files covering exactly the same old
held-out records. The original training source and all earlier results remain.
