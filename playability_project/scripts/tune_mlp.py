"""Small registered validation-only search, seed checks, then one final test."""

import argparse
from contextlib import redirect_stdout
import itertools
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from prepare_dataset import file_hash, load_prepared
from train_mlp import evaluate_split, make_model, run_training, save_figures

PROJECT = Path(__file__).resolve().parents[1]


def validation_key(row):
    """Only validation performance and model size can determine ranking."""
    return (-row["validation_balanced_accuracy"], -row["validation_unplayable_f1"], row["parameters"])


def candidate_grid():
    result = []
    for i, (hidden, rate, regularization) in enumerate(itertools.product(
        ((64, 16), (128, 32), (256, 64)), (0.001, 0.0003),
        (("mild", 0.2, 0.0001), ("strong", 0.4, 0.001)),
    ), 1):
        name, dropout, decay = regularization
        result.append({"id": f"mlp_{i:02d}", "hidden_sizes": list(hidden),
                       "learning_rate": rate, "dropout": dropout,
                       "weight_decay": decay, "regularization": name})
    return result


def fit_candidate(candidate, seed, directory, prepared_dir, device):
    directory.mkdir(parents=True, exist_ok=False)
    # Keep logs separate so a study's progress remains readable.
    with (directory / "training.log").open("w", encoding="utf-8") as log:
        with redirect_stdout(log):
            metrics = run_training(
                prepared_dir, directory / "run", epochs=100, patience=12,
                device=device, seed=seed, hidden_sizes=candidate["hidden_sizes"],
                learning_rate=candidate["learning_rate"],
                weight_decay=candidate["weight_decay"], dropout=candidate["dropout"],
                evaluate_test=False,
            )
    if "test" in metrics or metrics["test_evaluated"]:
        raise RuntimeError("A tuning trial must not produce test metrics")
    validation = metrics["validation"]["scenes"]
    return {"candidate_id": candidate["id"], "seed": seed,
            "run_dir": str((directory / "run").resolve()),
            "parameters": metrics["config"]["parameters"], "best_epoch": metrics["best_epoch"],
            "validation_balanced_accuracy": validation["balanced_accuracy"],
            "validation_unplayable_f1": validation["unplayable"]["f1"],
            "validation_accuracy": validation["accuracy"]}


def evaluate_selected(prepared_dir, source_run, destination, selection_path, device):
    """Call only after the selected configuration/seed is frozen on disk."""
    if not selection_path.exists():
        raise ValueError("Selection must be written before test evaluation")
    splits, manifest = load_prepared(prepared_dir)
    metrics = json.loads((source_run / "metrics.json").read_text())
    config = metrics["config"]
    if config["splits_sha256"] != manifest["splits_sha256"]:
        raise ValueError("Selected checkpoint and prepared splits disagree")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(source_run / "best_model.pt", map_location=device, weights_only=True)
    model = make_model(config["hidden_sizes"], config["dropout"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    destination.mkdir(parents=True, exist_ok=False)
    for name in ("best_model.pt", "config.json", "history.json", "validation_predictions.csv"):
        shutil.copy2(source_run / name, destination / name)
    majority = int(config["train_unique_playable"] >= config["train_unique_unplayable"])
    metrics["test"] = evaluate_split(model, splits["test"], device, destination, "test", majority)
    metrics["test_evaluated"] = True
    metrics["selection_sha256"] = file_hash(selection_path)
    metrics["test_evaluation_policy"] = "Selected configuration and primary seed frozen before one final test evaluation"
    (destination / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    history = json.loads((source_run / "history.json").read_text())
    save_figures(history, metrics["test"]["scenes"], destination)
    return metrics


def run_study(prepared_dir, output_dir, device="auto"):
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Study directory must be empty; original studies are never overwritten")
    _, manifest = load_prepared(prepared_dir)
    grid = candidate_grid()
    seeds = [6640, 6641, 6642]
    plan = {
        "schema_version": 1, "candidates": grid, "screening_seed": seeds[0],
        "finalist_count": 2, "stability_seeds": seeds, "primary_test_seed": seeds[0],
        "threshold": 0.5, "epochs_max": 100, "patience": 12,
        "ranking": "Validation balanced accuracy, then unplayable F1, then fewer parameters",
        "final_ranking": "Mean validation balanced accuracy across three seeds, then mean unplayable F1, then fewer parameters",
        "test_policy": "No candidate test inference. Freeze configuration and primary seed before testing selected checkpoint once.",
        "prior_test_exposure": "The original baseline test results were already reported; this is an exploratory tuning comparison on the same held-out set.",
        "regularization_policy": "Compare paired mild(dropout=.2, decay=.0001) versus strong(.4, .001); individual effects are not isolated.",
        "source_sha256": manifest["source_sha256"], "splits_sha256": manifest["splits_sha256"],
        "training_code_sha256": file_hash(PROJECT / "scripts/train_mlp.py"),
        "tuning_code_sha256": file_hash(Path(__file__)),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "tuning_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    shutil.copy2(PROJECT / "scripts/train_mlp.py", output_dir / "train_mlp_snapshot.py")
    shutil.copy2(Path(__file__), output_dir / "tune_mlp_snapshot.py")
    screening = []
    for i, candidate in enumerate(grid, 1):
        print(f"Screening {i}/{len(grid)}: {candidate}", flush=True)
        row = fit_candidate(candidate, seeds[0], output_dir / "screening" / candidate["id"], prepared_dir, device)
        screening.append(row)
        (output_dir / "screening_results.json").write_text(json.dumps(screening, indent=2) + "\n")
        print(f"  validation balanced accuracy={row['validation_balanced_accuracy']:.4f}; "
              f"unplayable F1={row['validation_unplayable_f1']:.4f}", flush=True)
    finalists = sorted(screening, key=validation_key)[:2]
    configurations = {c["id"]: c for c in grid}
    stability, all_runs = [], screening[:]
    for first in finalists:
        candidate = configurations[first["candidate_id"]]
        seed_rows = [first]
        for seed in seeds[1:]:
            print(f"Seed check: {candidate['id']} seed={seed}", flush=True)
            row = fit_candidate(candidate, seed, output_dir / "seed_checks" / f"{candidate['id']}_{seed}", prepared_dir, device)
            seed_rows.append(row)
            all_runs.append(row)
            (output_dir / "all_validation_runs.json").write_text(json.dumps(all_runs, indent=2) + "\n")
        stability.append({
            "candidate_id": candidate["id"], "parameters": first["parameters"], "runs": seed_rows,
            "validation_balanced_accuracy": float(np.mean([r["validation_balanced_accuracy"] for r in seed_rows])),
            "validation_balanced_accuracy_std": float(np.std([r["validation_balanced_accuracy"] for r in seed_rows], ddof=1)),
            "validation_unplayable_f1": float(np.mean([r["validation_unplayable_f1"] for r in seed_rows])),
        })
        (output_dir / "stability_results.json").write_text(json.dumps(stability, indent=2) + "\n")
    selected = min(stability, key=validation_key)
    primary = next(r for r in selected["runs"] if r["seed"] == seeds[0])
    selection = {
        "candidate": configurations[selected["candidate_id"]], "seed": seeds[0],
        "validation_selection": selected, "primary_run": primary,
        "threshold": 0.5, "plan_sha256": file_hash(output_dir / "tuning_plan.json"),
        "test_inference_performed_at_selection": False,
    }
    selection_path = output_dir / "selection.json"
    selection_path.write_text(json.dumps(selection, indent=2) + "\n")
    print(f"Frozen selection: {selection['candidate']}; primary seed={seeds[0]}. Evaluating test now.", flush=True)
    result = evaluate_selected(prepared_dir, Path(primary["run_dir"]), output_dir / "selected_model", selection_path, device)
    print(f"Final test balanced accuracy={result['test']['scenes']['balanced_accuracy']:.4f}; "
          f"accuracy={result['test']['scenes']['accuracy']:.4f}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, default=PROJECT / "data/main_v2_prepared")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "outputs/mlp_tuning")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    run_study(args.prepared_dir, args.output_dir, args.device)


if __name__ == "__main__":
    main()
