"""Train a small tile MLP on fixed, prompt/layout-disjoint prepared splits."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import time

# Required by deterministic CUDA matrix operations; set before CUDA initializes.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)

from prepare_dataset import file_hash, layout_key, load_prepared, record_id

PROJECT = Path(__file__).resolve().parents[1]


def unique_rows(rows):
    """Keep the first draw of each evaluated layout, within this split only."""
    seen = set()
    result = []
    for row in rows:
        key = layout_key(row)
        if key not in seen:
            seen.add(key)
            result.append(row)
    return result


def encode_tiles(rows):
    tiles = torch.tensor([r["level"] for r in rows], dtype=torch.long)
    # Integer IDs -> (N,H,W,C) -> (N,C,H,W); the model flattens to 3328.
    inputs = torch.nn.functional.one_hot(tiles, num_classes=13).permute(0, 3, 1, 2).float()
    labels = torch.tensor([r["playable"] for r in rows], dtype=torch.float32)
    return inputs, labels


def make_model(hidden_sizes=(256, 64), dropout=0.2):
    if not hidden_sizes or any(size < 1 for size in hidden_sizes) or not 0 <= dropout < 1:
        raise ValueError("Positive hidden sizes and dropout in [0, 1) are required")
    layers = [nn.Flatten()]
    width = 13 * 16 * 16
    for size in hidden_sizes:
        layers.extend([nn.Linear(width, size), nn.ReLU(), nn.Dropout(dropout)])
        width = size
    layers.append(nn.Linear(width, 1))
    return nn.Sequential(*layers)


def classification_metrics(labels, scores, threshold=0.5):
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores)
    predicted = (scores >= threshold).astype(int)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predicted, labels=[0, 1], zero_division=0
    )
    return {
        "records": len(labels), "threshold": threshold,
        "accuracy": float(accuracy_score(labels, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "macro_f1": float(np.mean(f1)),
        "confusion_matrix_true_rows_predicted_columns_0_1": confusion_matrix(labels, predicted, labels=[0, 1]).tolist(),
        "unplayable": {"precision": float(precision[0]), "recall": float(recall[0]), "f1": float(f1[0]), "support": int(support[0])},
        "playable": {"precision": float(precision[1]), "recall": float(recall[1]), "f1": float(f1[1]), "support": int(support[1])},
        "roc_auc_playable": float(roc_auc_score(labels, scores)),
        "average_precision_unplayable": float(average_precision_score(1 - labels, 1 - scores)),
    }


def predict(model, inputs, device, batch_size=256):
    model.eval()
    result = []
    with torch.inference_mode():
        for batch in inputs.split(batch_size):
            result.append(model(batch.to(device)).squeeze(1).sigmoid().cpu())
    return torch.cat(result).numpy()


def write_predictions(path, rows, scores, threshold=0.5):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["record_id", "prompt_id", "seed", "layout_sha256", "true_label", "playable_score", "predicted_label"])
        writer.writeheader()
        for row, score in zip(rows, scores):
            writer.writerow({"record_id": record_id(row), "prompt_id": row["prompt_id"],
                             "seed": row["seed"], "layout_sha256": row["layout_sha256"],
                             "true_label": row["playable"], "playable_score": float(score),
                             "predicted_label": int(score >= threshold)})


def save_figures(history, test_metrics, directory, split_name="test", model_name="Tile MLP"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].plot(epochs, [r["train_weighted_loss"] for r in history], label="Train weighted BCE")
    axes[0].plot(epochs, [r["validation_weighted_loss"] for r in history], label="Validation weighted BCE")
    axes[0].set(xlabel="Epoch", ylabel="Loss")
    axes[0].legend()
    axes[1].plot(epochs, [r["validation_balanced_accuracy"] for r in history])
    axes[1].set(xlabel="Epoch", ylabel="Validation balanced accuracy", ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(directory / "learning_curves.png", dpi=160)
    plt.close(fig)

    matrix = np.asarray(test_metrics["confusion_matrix_true_rows_predicted_columns_0_1"])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(matrix, cmap="Blues")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Unplayable", "Playable"],
           yticklabels=["Unplayable", "Playable"], xlabel="Predicted", ylabel="A* label",
           title=f"{model_name}: {split_name} scenes")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(directory / f"{split_name}_confusion_matrix.png", dpi=160)
    plt.close(fig)


def evaluate_split(model, rows, device, output_dir, name, majority):
    inputs, labels = encode_tiles(rows)
    scores = predict(model, inputs, device)
    indices, seen = [], set()
    for i, row in enumerate(rows):
        key = layout_key(row)
        if key not in seen:
            seen.add(key)
            indices.append(i)
    result = {
        "scenes": classification_metrics(labels.numpy(), scores),
        "unique_layouts": classification_metrics(labels.numpy()[indices], scores[indices]),
        "training_majority_baseline": classification_metrics(labels.numpy(), np.full(len(rows), majority)),
    }
    write_predictions(output_dir / f"{name}_predictions.csv", rows, scores)
    return result


def run_training(prepared_dir, output_dir, epochs=100, patience=12, device="auto", seed=6640,
                 hidden_sizes=(256, 64), learning_rate=0.001, weight_decay=0.0001,
                 dropout=0.2, evaluate_test=True, model_factory=None,
                 architecture=None, model_metadata=None):
    """Tune with evaluate_test=False; test inference is restricted to final runs."""
    if epochs < 1 or patience < 1:
        raise ValueError("Epochs and patience must be positive")
    if learning_rate <= 0 or weight_decay < 0:
        raise ValueError("Learning rate must be positive and weight decay nonnegative")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Run directory is not empty; use a new --output-dir")
    splits, manifest = load_prepared(prepared_dir)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
    output_dir.mkdir(parents=True, exist_ok=True)
    train_rows = unique_rows(splits["train"])
    train_x, train_y = encode_tiles(train_rows)
    val_x, val_y = encode_tiles(splits["validation"])
    positives = int(train_y.sum())
    negatives = len(train_y) - positives
    if not positives or not negatives:
        raise ValueError("Training requires both labels")
    pos_weight = negatives / positives
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    loader = DataLoader(TensorDataset(train_x, train_y), batch_size=64, shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    # A small model hook lets the CNN reuse the exact data/loss/checkpoint logic.
    model = (model_factory() if model_factory is not None else make_model(hidden_sizes, dropout)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    config = {
        "architecture": architecture or "Flatten(13,16,16) -> " + " -> ".join(
            f"{size}/ReLU/Dropout({dropout})" for size in hidden_sizes) + " -> 1 logit",
        "hidden_sizes": list(hidden_sizes) if model_factory is None else None,
        "model_metadata": model_metadata or {"kind": "mlp", "name": "Tile MLP"},
        "parameters": sum(p.numel() for p in model.parameters()), "seed": seed,
        "device": device, "torch_version": str(torch.__version__), "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if device.startswith("cuda") else None,
        "epochs_max": epochs, "patience": patience, "batch_size": 64,
        "learning_rate": learning_rate, "weight_decay": weight_decay, "dropout": dropout,
        "evaluate_test": evaluate_test,
        "loss": "BCEWithLogitsLoss", "positive_class": "playable=1", "pos_weight": pos_weight,
        "threshold": 0.5, "selection_metric": "validation scene-weighted balanced accuracy; ties use lower weighted BCE",
        "training_policy": "First draw per evaluated layout in training only; class weight derived from this unique training set",
        "evaluation_policy": "Primary metrics use every held-out scene; secondary metrics use unique evaluated layouts",
        "score_warning": "Sigmoid scores from class-weighted loss are not calibrated playability probabilities",
        "train_unique_records": len(train_rows), "train_unique_playable": positives,
        "train_unique_unplayable": negatives, "source_sha256": manifest["source_sha256"],
        "cleaned_sha256": manifest["cleaned_sha256"], "splits_sha256": manifest["splits_sha256"],
        "prepared_dir": str(prepared_dir.resolve()),
        "training_code_sha256": file_hash(Path(__file__)),
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Device: {device}; unique training layouts: {len(train_rows)}; pos_weight: {pos_weight:.4f}", flush=True)
    history = []
    best_accuracy, best_loss, best_epoch, stale = -1.0, float("inf"), 0, 0
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs).squeeze(1)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
        scores = predict(model, val_x, device)
        # Loss on validation is computed without training dropout.
        with torch.inference_mode():
            val_loss = criterion(model(val_x.to(device)).squeeze(1), val_y.to(device)).item()
        val_metrics = classification_metrics(val_y.numpy(), scores)
        accuracy = val_metrics["balanced_accuracy"]
        history.append({"epoch": epoch, "train_weighted_loss": total_loss / len(train_y),
                        "validation_weighted_loss": val_loss, "validation_balanced_accuracy": accuracy,
                        "validation_accuracy": val_metrics["accuracy"]})
        better = accuracy > best_accuracy + 1e-9 or (abs(accuracy - best_accuracy) <= 1e-9 and val_loss < best_loss)
        if better:
            best_accuracy, best_loss, best_epoch, stale = accuracy, val_loss, epoch, 0
            torch.save({"state_dict": model.state_dict(), "config": config, "epoch": epoch}, output_dir / "best_model.pt")
        else:
            stale += 1
        (output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        print(f"Epoch {epoch:03d}: loss={history[-1]['train_weighted_loss']:.4f} "
              f"val_balanced_accuracy={accuracy:.4f}" + (" *" if better else ""), flush=True)
        if stale >= patience:
            break
    checkpoint = torch.load(output_dir / "best_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    metrics = {"best_epoch": best_epoch, "epochs_completed": len(history), "test_evaluated": evaluate_test,
               "training_seconds": time.perf_counter() - started, "config": config}
    metrics["train_unique"] = classification_metrics(train_y.numpy(), predict(model, train_x, device))
    majority = int(positives >= negatives)
    for name in (("validation", "test") if evaluate_test else ("validation",)):
        metrics[name] = evaluate_split(model, splits[name], device, output_dir, name, majority)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    final_split = "test" if evaluate_test else "validation"
    save_figures(history, metrics[final_split]["scenes"], output_dir, final_split,
                 model_name=config["model_metadata"]["name"])
    print(f"Best epoch: {best_epoch}; {final_split} balanced accuracy: "
          f"{metrics[final_split]['scenes']['balanced_accuracy']:.4f}", flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, default=PROJECT / "data/main_v2_prepared")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "outputs/mlp_baseline")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=6640)
    parser.add_argument("--hidden-sizes", type=int, nargs="+", default=[256, 64])
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--validation-only", action="store_true", help="Do not encode, predict, or score test examples")
    args = parser.parse_args()
    run_training(args.prepared_dir, args.output_dir, args.epochs, args.patience, args.device, args.seed,
                 args.hidden_sizes, args.learning_rate, args.weight_decay, args.dropout,
                 evaluate_test=not args.validation_only)


if __name__ == "__main__":
    main()
