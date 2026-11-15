"""Retrain two frozen MLP configurations using only the larger training cohort."""

import argparse
from contextlib import redirect_stdout
import hashlib
import json
from pathlib import Path
import shutil

from prepare_dataset import file_hash, load_prepared
from train_mlp import run_training

PROJECT = Path(__file__).resolve().parents[1]


def heldout_hash(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def run_comparison(prepared_dir, output_dir, device="auto"):
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Comparison directory must be empty; previous runs are preserved")
    original, old_manifest = load_prepared(PROJECT / "data/main_v2_prepared")
    expanded, new_manifest = load_prepared(prepared_dir)
    for name in ("validation", "test"):
        if original[name] != expanded[name]:
            raise ValueError(f"The {name} cohort changed; this is not a controlled comparison")
    sources = new_manifest["source_inputs"]
    if (file_hash(PROJECT / "data/main_dataset_v2.jsonl") != sources["v2_raw_sha256"]
            or file_hash(PROJECT / "data/main_dataset_v3_10000.jsonl") != sources["v3_raw_sha256"]):
        raise ValueError("A raw source changed after preparation")
    previous_runs = {
        "original_architecture": PROJECT / "outputs/mlp_baseline",
        "selected_architecture": PROJECT / "outputs/mlp_tuning/selected_model",
    }
    configurations = []
    for name, path in previous_runs.items():
        old = json.loads((path / "metrics.json").read_text())
        c = old["config"]
        configurations.append({
            "name": name, "previous_run": str(path.resolve()),
            "previous_metrics_sha256": file_hash(path / "metrics.json"),
            "hidden_sizes": c.get("hidden_sizes", [256, 64]),
            "seed": c["seed"], "learning_rate": c["learning_rate"],
            "weight_decay": c["weight_decay"], "dropout": c["dropout"],
            "epochs": c["epochs_max"], "patience": c["patience"],
        })
    plan = {
        "configurations": configurations,
        "policy": "Both model configurations are fixed before fitting. Validation selects epochs only. Evaluate each predeclared model once on the unchanged test set; no threshold or hyperparameter tuning.",
        "threshold": 0.5,
        "class_weight_policy": "Same BCE pos_weight=training negatives/positives formula; coefficient is recomputed from the expanded unique training labels",
        "original_splits_sha256": old_manifest["splits_sha256"],
        "expanded_splits_sha256": new_manifest["splits_sha256"],
        "heldout_hashes": {name: heldout_hash(original[name]) for name in ("validation", "test")},
        "source_inputs": sources,
        "training_code_sha256": file_hash(PROJECT / "scripts/train_mlp.py"),
        "comparison_code_sha256": file_hash(Path(__file__)),
        "limitations": "Single seed per architecture, prior exposure to the same test set, and expansion changes composition as well as sample size. Epoch limits are unchanged, not optimizer-step matched.",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "comparison_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    shutil.copy2(PROJECT / "scripts/train_mlp.py", output_dir / "train_mlp_snapshot.py")
    shutil.copy2(Path(__file__), output_dir / "comparison_snapshot.py")
    results = {}
    for c in configurations:
        print(f"Training {c['name']}: hidden={c['hidden_sizes']}, LR={c['learning_rate']}, seed={c['seed']}", flush=True)
        with (output_dir / f"{c['name']}.log").open("w", encoding="utf-8") as log, redirect_stdout(log):
            metrics = run_training(
                prepared_dir, output_dir / c["name"], epochs=c["epochs"], patience=c["patience"],
                device=device, seed=c["seed"], hidden_sizes=c["hidden_sizes"],
                learning_rate=c["learning_rate"], weight_decay=c["weight_decay"],
                dropout=c["dropout"], evaluate_test=True,
            )
        previous = json.loads((Path(c["previous_run"]) / "metrics.json").read_text())
        results[c["name"]] = {
            "configuration": c, "previous_test": previous["test"], "expanded_test": metrics["test"],
            "previous_best_epoch": previous["best_epoch"], "expanded_best_epoch": metrics["best_epoch"],
            "expanded_validation": metrics["validation"],
        }
        (output_dir / "comparison.json").write_text(json.dumps(results, indent=2) + "\n")
        test = metrics["test"]["scenes"]
        print(f"{c['name']}: accuracy={test['accuracy']:.4f}, balanced accuracy={test['balanced_accuracy']:.4f}, "
              f"unplayable recall={test['unplayable']['recall']:.4f}, F1={test['unplayable']['f1']:.4f}; "
              f"best epoch={metrics['best_epoch']}", flush=True)
    for name in ("validation", "test"):
        if heldout_hash(expanded[name]) != plan["heldout_hashes"][name]:
            raise ValueError("Held-out rows changed during training")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, default=PROJECT / "data/main_v3_training_prepared")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "outputs/mlp_data_comparison")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    run_comparison(args.prepared_dir, args.output_dir, args.device)


if __name__ == "__main__":
    main()
