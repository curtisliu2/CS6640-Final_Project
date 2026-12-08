> Historical experiment record. Current prompt threshold is 0.836 and matching predictor timings are complete; see [CURRENT_RESULTS.md](CURRENT_RESULTS.md). The original training results below are retained for provenance.

# Tile CNN baseline

The first CNN is trained using the same expanded cohort and fixed held-out sets
as the larger-data MLP comparison. Raw files, split assignments, and prior model
artifacts remain unchanged.

## Model and protocol

```text
13 x 16 x 16 one-hot tiles
-> Conv 13->32, 3x3 padding 1 -> ReLU -> MaxPool 2x2
-> Conv 32->64, 3x3 padding 1 -> ReLU -> MaxPool 2x2
-> Flatten 64x4x4 = 1024
-> Dense 64 -> ReLU -> Dropout 0.2
-> Dense 1 logit
```

There are **87,937 parameters**. This small CNN follows the convolution/ReLU/
pooling idea; it is not the full AlexNet architecture.

The shared `train_mlp.py` training loop supplies exactly the same one-hot
encoding, deduplicated training policy, class-weighted BCE, validation checkpoint
criterion, metric definitions, and prediction format. A small model-factory hook
allows the CNN to reuse that loop; old trainer snapshots preserve MLP provenance.

- Training: 9,274 unique layouts, 7,938 playable / 1,336 unplayable.
- Validation/test: unchanged 750/748 scenes, also reported on 501/507 unique layouts.
- Seed 6640; Adam LR 0.001; weight decay 0.0001; batch 64; dropout 0.2.
- BCE pos_weight = 1336/7938 = 0.168304; fixed threshold 0.5.
- Maximum 100 epochs; patience 12. Validation balanced accuracy selects epochs;
  lower validation weighted BCE breaks ties.
- Deterministic CUDA/cuDNN; TF32 disabled. One predeclared CNN, with no CNN
  hyperparameter search or adjustment based on test results.

Validation selected **epoch 26**; training stopped after **38 epochs**.

## Same held-out test scenes

| Model | Accuracy | Balanced accuracy | Unplayable precision | Unplayable recall | Unplayable F1 | ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Expanded MLP 256/64 | 69.52% | 75.26% | 30.00% | 83.33% | 0.4412 | 0.8167 |
| Expanded MLP 64/16 | 73.40% | 77.14% | 33.09% | 82.41% | 0.4721 | 0.8133 |
| CNN | **86.10%** | **83.41%** | **51.19%** | 79.63% | **0.6232** | **0.8976** |
| Always playable | 85.56% | 50.00% | 0% | 0% | 0 | 0.5000 |

The CNN detects **86/108 unplayable scenes** and falsely rejects **82/640 playable
scenes**. The smaller MLP detects 89, but falsely rejects 180. The CNN sacrifices
three detections while avoiding 98 false alarms.

On distinct test layouts, CNN accuracy is 83.04%, balanced accuracy 81.25%, and
unplayable F1 0.6387. Validation scene-level balanced accuracy is 75.64% and ROC
AUC is 0.8468. All scene-weighted and unique-layout metrics are retained.

## Interpretation

This run supports spatial learning for the tile task: CNN accuracy, balanced
accuracy, minority precision/F1, and ranking improve over both MLPs. Recall is
slightly lower. It has fewer parameters than either MLP, and its learning rate
matches the larger MLP but differs from the tuned smaller MLP; this is not a
capacity-matched proof that convolution alone caused the improvement.

The accuracy margin over always-playable is only four correct scenes. Do not
claim significance from that margin. Minority recall and balanced accuracy are
more meaningful improvements over that baseline.

Overfitting remains (96.62% unique-training balanced accuracy versus 75.64% on
validation). This is one architecture/seed on an already-used test set, not proof
of universal superiority. Scores remain uncalibrated, and speed versus A* was not measured in this original run. A later matching benchmark is recorded in CURRENT_RESULTS.md.

## Run and inspect

```powershell
python playability_project/scripts/train_cnn.py --device cuda --output-dir playability_project/outputs/cnn_repeat
python -m unittest discover -s playability_project/tests -p test_cnn.py -v
```

The output directory must be empty. Training writes a plan before fitting and
saves checkpoints/config/history/predictions/figures under its `run/` subfolder.

The completed experiment is in `outputs/cnn_baseline/`; open `train_cnn.ipynb`
for an executed walkthrough. The notebook loads saved results without retraining
by default. To retrain, choose an empty experiment directory and enable its flag.

Verification covered CNN spatial dimensions, finite gradients, the shared
validation-only test guard, MLP regression checks, checkpoint selection, exact
held-out prediction alignment, and raw/split/code hashes. No previous model or
source dataset was overwritten. The next core predictor is the prompt encoder
plus MLP using the same held-out prompt groups.
