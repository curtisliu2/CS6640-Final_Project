# Current results: validation-guided prompt threshold 0.836

The current prompt threshold is fixed at **0.836**. Tile thresholds remain 0.50.
Validation failure F1 is maximized by a cutoff near 0.835760504; 0.836 produces exactly the same validation predictions and F1 (0.4010).
This choice uses validation labels, not test labels, but follows previously reported test results, so it remains exploratory.
It is best for the observed validation failure-F1 objective, not every metric or future dataset.
No retraining, score changes, or held-out record changes occurred.
Historical runs remain under outputs/prompt_baseline (0.50) and outputs/prompt_threshold080 (0.80).
Current evaluation is outputs/prompt_threshold0836.

| Model | Accuracy | Precision | Recall | F1 | Time (ms, CPU) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prompt Model (0.836) | 57.22% | 21.20% | 72.22% | 0.3277 | 2.0290 |
| Tile MLP | 73.40% | 33.09% | 82.41% | 0.4721 | 0.0573 |
| Tile CNN | 86.10% | 51.19% | 79.63% | 0.6232 | 0.1349 |

Precision, recall, and F1 concern detecting unplayable scenes. Accuracy uses all 748 test scenes.
At 0.836 the prompt model catches 78/108 failures, misses 30, and creates 290 false alarms.
Validation: 68.93% accuracy, 27.86% precision, 71.56% recall, F1 0.4010.
At the historical 0.80 rule, test accuracy was 70.05%, precision 23.64%, recall 48.15%, F1 0.3171, and false alarms 168.
The change finds 26 more test failures but incorrectly flags 122 more playable scenes; test accuracy falls to 57.22%.
The historical 0.50 rule called every scene playable (85.56% accuracy, zero failure recall/F1).

## Matching timing measurements

Ten distinct evaluated test layouts sampled uniformly with seed 6640, no outcome filtering.
Each predictor: batch one, 20 warm-ups and 100 timed predictions per layout/device.
CPU: one PyTorch thread. GPU: RTX 5070. Models are loaded before timing.
Prompt includes tokenization, full frozen encoder, pooling, head, and result retrieval; no cached embeddings.
Tiles include one-hot encoding, transfer, network, and score retrieval. Loading/setup are recorded separately.

A* was rerun three times per layout. It averages 1.049774 seconds per level, including text conversion, temporary-file writing, fresh Java startup, simulation, parsing, and shutdown.
All 30 runs report valid outcomes then the existing closeWindow exception. Outcomes agree across repetitions.
Ten-layout agreement is 9/10 prompt, 6/10 MLP, and 10/10 CNN; these counts do not replace the 748-scene evaluation.

| Model | CPU time (ms) | GPU time (ms) |
| --- | ---: | ---: |
| Prompt Model | 2.0290 | 1.4851 |
| Tile MLP | 0.0573 | 0.2414 |
| Tile CNN | 0.1349 | 0.3319 |

## Reproduce without training

Run evaluate_prompt_threshold.py, benchmark_models.py, compare_models.py, and prepare_paper_assets.py under scripts/ in the existing project environment. Then run and save project_review.ipynb. predict_prompt.py defaults to 0.836.
The validation_threshold_analysis.json artifact records the selection objective and rounded-threshold equivalence.
