"""Train the first tile CNN using the frozen expanded cohort and MLP protocol."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import shutil

# Import the trainer first so its deterministic CUDA environment is set early.
from train_mlp import run_training, unique_rows
from prepare_dataset import file_hash, load_prepared
import torch
from torch import nn

PROJECT = Path(__file__).resolve().parents[1]
ARCHITECTURE = (
    "13x16x16 -> Conv(13,32,3,pad=1)/ReLU/MaxPool(2) -> "
    "Conv(32,64,3,pad=1)/ReLU/MaxPool(2) -> Flatten(1024) -> "
    "Dense(64)/ReLU/Dropout(0.2) -> 1 logit"
)


def make_cnn(dropout=0.2):
    if not 0 <= dropout < 1:
        raise ValueError("Dropout must be in [0, 1)")
    return nn.Sequential(
        nn.Conv2d(13, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(64 * 4 * 4, 64), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(64, 1),
    )


def content_hash(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def run_cnn(prepared_dir, output_dir, device="auto", seed=6640, epochs=100, patience=12):
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("CNN output must be empty; earlier experiments are preserved")
    splits, manifest = load_prepared(prepared_dir)
    reference, _ = load_prepared(PROJECT / "data/main_v2_prepared")
    for name in ("validation", "test"):
        if splits[name] != reference[name]:
            raise ValueError(f"The fixed {name} records changed")
    for name, relative_path in (("v2_raw_sha256", "data/main_dataset_v2.jsonl"),
                                ("v3_raw_sha256", "data/main_dataset_v3_10000.jsonl")):
        if file_hash(PROJECT / relative_path) != manifest["source_inputs"][name]:
            raise ValueError("A raw source changed after preparation")
    metadata = {"kind": "cnn", "name": "Tile CNN", "conv_channels": [32, 64],
                "kernel_size": 3, "padding": 1, "pool_size": 2, "dense_units": 64,
                "model_code_sha256": file_hash(Path(__file__))}
    plan = {"architecture": ARCHITECTURE, "model_metadata": metadata, "seed": seed,
            "epochs_max": epochs, "patience": patience, "batch_size": 64,
            "learning_rate": 0.001, "weight_decay": 0.0001, "dropout": 0.2,
            "threshold": 0.5, "training_unique_layouts": len(unique_rows(splits["train"])),
            "checkpoint_policy": "Validation balanced accuracy; ties use validation weighted BCE",
            "training_policy": "Same unique-layout training, class-weight formula, encoding, and metrics as expanded MLP runs",
            "test_policy": "Single predeclared CNN; test evaluation only after validation checkpoint selection. No test-based tuning.",
            "heldout_hashes": {name: content_hash(splits[name]) for name in ("validation", "test")},
            "splits_sha256": manifest["splits_sha256"], "source_inputs": manifest["source_inputs"],
            "trainer_code_sha256": file_hash(PROJECT / "scripts/train_mlp.py"),
            "limitations": "Single seed and architecture; not parameter-count matched to the MLPs; held-out results were previously reported for other models."}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "experiment_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    shutil.copy2(Path(__file__), output_dir / "train_cnn_snapshot.py")
    shutil.copy2(PROJECT / "scripts/train_mlp.py", output_dir / "shared_trainer_snapshot.py")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    result = run_training(
        prepared_dir, output_dir / "run", epochs=epochs, patience=patience,
        device=device, seed=seed, learning_rate=0.001, weight_decay=0.0001,
        dropout=0.2, evaluate_test=True, model_factory=partial(make_cnn, dropout=0.2),
        architecture=ARCHITECTURE, model_metadata=metadata,
    )
    for name in ("validation", "test"):
        if content_hash(splits[name]) != plan["heldout_hashes"][name]:
            raise ValueError("Held-out data changed during training")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, default=PROJECT / "data/main_v3_training_prepared")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "outputs/cnn_baseline")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=6640)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=12)
    args = parser.parse_args()
    run_cnn(args.prepared_dir, args.output_dir, args.device, args.seed, args.epochs, args.patience)


if __name__ == "__main__":
    main()
