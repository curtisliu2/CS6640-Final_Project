"""Export aligned saved-model comparisons; never retrain or select a model."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from prepare_dataset import file_hash, load_prepared, record_id
from train_mlp import classification_metrics

PROJECT = Path(__file__).resolve().parents[1]
RUNS = [
    ("mlp_original", "Tile MLP 256/64 (original data)", "outputs/mlp_baseline"),
    ("mlp_tuned", "Tile MLP 64/16 (original data)", "outputs/mlp_tuning/selected_model"),
    ("mlp_expanded", "Tile MLP 256/64 (expanded data)", "outputs/mlp_data_comparison/original_architecture"),
    ("mlp_small_expanded", "Tile MLP 64/16 (expanded data)", "outputs/mlp_data_comparison/selected_architecture"),
    ("cnn", "Tile CNN (expanded data)", "outputs/cnn_baseline/run"),
    ("prompt", "Prompt encoder + MLP", "outputs/prompt_threshold0836"),
]


def read_predictions(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def validate_predictions(predictions, expected, threshold=0.5):
    """Keep the exact scene cohort/order and reject corrupt or mismatched scores."""
    if len(predictions) != len(expected):
        raise ValueError("Prediction count differs from the fixed cohort")
    for row, reference in zip(predictions, expected):
        for key in ("record_id", "prompt_id", "seed", "layout_sha256", "true_label"):
            if str(row[key]) != str(reference[key]):
                raise ValueError(f"Prediction cohort mismatch: {key}")
        score = float(row["playable_score"])
        if not np.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid prediction score")
        if int(row["predicted_label"]) != int(score >= threshold):
            raise ValueError(f"Prediction label differs from fixed threshold {threshold}")


def reference_rows(rows):
    return [{"record_id": record_id(r), "prompt_id": r["prompt_id"], "seed": r["seed"],
             "layout_sha256": r["layout_sha256"], "true_label": r["playable"]} for r in rows]


def export_comparison(project=PROJECT, source_project=None):
    source_project = source_project or project
    original, old_manifest = load_prepared(source_project / "data/main_v2_prepared")
    expanded, manifest = load_prepared(source_project / "data/main_v3_training_prepared")
    for name in ("validation", "test"):
        if original[name] != expanded[name]:
            raise ValueError("Original and expanded held-out records differ")
    references = {name: reference_rows(expanded[name]) for name in ("validation", "test")}
    bundle = {"schema_version": 1, "threshold": 0.5, "thresholds": {"prompt": 0.836, "default": 0.5},
              "comparison_policy": "Descriptive comparison of all predeclared saved runs. Prompt threshold 0.836 follows validation failure-F1 analysis and user approval after earlier results; tiles retain 0.50. Exploratory post-hoc decision update; no retraining or test threshold optimization.",
              "cohort": {"validation_scenes": len(original["validation"]),
                         "test_scenes": len(original["test"]),
                         "test_playable": sum(r["playable"] for r in original["test"]),
                         "test_unplayable": sum(1 - r["playable"] for r in original["test"]),
                         "original_splits_sha256": old_manifest["splits_sha256"],
                         "expanded_splits_sha256": manifest["splits_sha256"],
                         "heldout_records_unchanged": True},
              "training_cohorts": {"original": old_manifest["splits"]["train"],
                                   "expanded": manifest["splits"]["train"]},
              "models": [], "sources": {}}
    predictions_export = []
    for model_id, name, relative in RUNS:
        run = project / relative
        if not run.is_dir():
            run = source_project / relative
        saved = json.loads((run / "metrics.json").read_text())
        config = saved.get("config", {})
        threshold = 0.836 if model_id == "prompt" else 0.5
        result = {"threshold": threshold, "id": model_id, "name": name, "run": relative,
                  "input": "Prompt text" if model_id == "prompt" else "13x16x16 tiles",
                  "parameters": saved.get("trainable_parameters", config.get("parameters")),
                  "train_units": None if model_id == "prompt" else config["train_unique_records"],
                  "train_unit_type": "distinct generation draws" if model_id == "prompt" else "distinct evaluated layouts",
                  "best_epoch": saved["best_epoch"], "seed": config.get("seed", 6640),
                  "train_unique_unplayable": config.get("train_unique_unplayable"),
                  "train_unique_playable": config.get("train_unique_playable"),
                  "score_policy": "Unweighted-BCE probability estimate" if model_id == "prompt" else "Class-weighted BCE score; not calibrated probability"}
        bundle["sources"][relative + "/metrics.json"] = file_hash(run / "metrics.json")
        history_path = run / "history.json"
        result["history"] = json.loads(history_path.read_text())
        bundle["sources"][relative + "/history.json"] = file_hash(history_path)
        if model_id == "prompt":
            result["decision_policy"] = saved.get("decision_policy", {})
            analysis_path = run / "validation_threshold_analysis.json"
            if analysis_path.exists():
                result["threshold_selection"] = json.loads(analysis_path.read_text())
                bundle["sources"][relative + "/validation_threshold_analysis.json"] = file_hash(analysis_path)
            plan = json.loads((run / "experiment_plan.json").read_text())
            result["train_units"] = plan["splits"]["train"]["unique_draws"]
            result["seed"] = plan["seed"]
            result["distinct_training_texts"] = plan["splits"]["train"]["distinct_texts"]
            bundle["prompt_probability_metrics"] = {
                split: {name: {key: value for key, value in entry.items() if key != "classification"}
                        for name, entry in saved[split].items()} for split in ("validation", "test")}
            bundle["training_playable_prior"] = saved["training_playable_prior"]
        for split in ("validation", "test"):
            path = run / f"{split}_predictions.csv"
            rows = read_predictions(path)
            validate_predictions(rows, references[split], threshold)
            # Original predictors return float32. Preserve subtraction/tie behavior
            # in average precision for the negative class (1 - score).
            scores = np.asarray([float(row["playable_score"]) for row in rows], dtype=np.float32)
            calculated = classification_metrics([int(r["true_label"]) for r in rows], scores, threshold=threshold)
            previous = saved[split]["prompt_model"]["classification"] if model_id == "prompt" else saved[split]["scenes"]
            for key in ("accuracy", "balanced_accuracy", "macro_f1", "roc_auc_playable", "average_precision_unplayable"):
                if not np.isclose(calculated[key], previous[key], atol=1e-10, rtol=0):
                    raise ValueError(f"Saved metrics disagree with predictions: {name} / {split} / {key}")
            if calculated["confusion_matrix_true_rows_predicted_columns_0_1"] != previous["confusion_matrix_true_rows_predicted_columns_0_1"]:
                raise ValueError("Saved confusion matrix disagrees with predictions")
            result[split] = calculated
            bundle["sources"][relative + f"/{split}_predictions.csv"] = file_hash(path)
            predictions_export.extend({"model_id": model_id, "split": split, **r} for r in rows)
        bundle["models"].append(result)
    majority = {"id": "majority", "name": "Always playable (training majority)",
                "input": "No scene or text", "parameters": 0, "train_units": None,
                "train_unit_type": "Training majority only", "best_epoch": None, "seed": None,
                "score_policy": "Constant class prediction; probability baseline is reported separately"}
    for split, rows in references.items():
        majority[split] = classification_metrics([int(r["true_label"]) for r in rows], np.ones(len(rows)))
        predictions_export.extend({"model_id": "majority", "split": split, **r,
                                   "playable_score": 1.0, "predicted_label": 1} for r in rows)
    bundle["models"].insert(0, majority)
    directory = project / "results"
    directory.mkdir(exist_ok=True)
    with (directory / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model_id", "split", "record_id", "prompt_id", "seed",
                                                    "layout_sha256", "true_label", "playable_score", "predicted_label"])
        writer.writeheader(); writer.writerows(predictions_export)
    runtime_path = directory / "runtime_comparison.json"
    if runtime_path.exists():
        bundle["runtime"] = json.loads(runtime_path.read_text())
        bundle["sources"]["results/runtime_comparison.json"] = file_hash(runtime_path)
    bundle["predictions_sha256"] = file_hash(directory / "predictions.csv")
    (directory / "comparison.json").write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    print(f"Verified and exported {len(bundle['models'])} models on identical 750/748 held-out scenes to {directory}")
    return bundle


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    export_comparison()
