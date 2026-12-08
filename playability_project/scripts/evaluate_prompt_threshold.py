"""Apply the fixed user-requested 0.836 prompt threshold without retraining."""
import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np
from prepare_dataset import file_hash
from train_mlp import classification_metrics

PROMPT_THRESHOLD = 0.836
PROJECT = Path(__file__).resolve().parents[1]


def evaluate(project=PROJECT, output=None):
    source = project / "outputs/prompt_baseline"
    output = output or project / "outputs/prompt_threshold0836"
    output.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((source / "metrics.json").read_text())
    metrics["threshold"] = PROMPT_THRESHOLD
    policy = {"threshold": PROMPT_THRESHOLD, "source_run": "outputs/prompt_baseline",
              "selection": "0.836 is the rounded validation failure-F1 threshold; it matches the validation-optimal decisions at 0.835760504. User fixed this value after earlier results were reported; no test-based threshold search.",
              "scope": "Post-hoc exploratory decision-rule update; scores, weights, and held-out records unchanged.",
              "source_predictions_sha256": {}}
    for split in ("validation", "test"):
        path = source / f"{split}_predictions.csv"
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames
            rows = list(reader)
        for row in rows:
            row["predicted_label"] = int(float(row["playable_score"]) >= PROMPT_THRESHOLD)
        with (output / path.name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        scores = np.asarray([float(r["playable_score"]) for r in rows], dtype=np.float32)
        labels = [int(r["true_label"]) for r in rows]
        metrics[split]["prompt_model"]["classification"] = classification_metrics(labels, scores, PROMPT_THRESHOLD)
        metrics[split]["training_prior_baseline"]["classification"] = classification_metrics(
            labels, np.full(len(rows), metrics["training_playable_prior"]), PROMPT_THRESHOLD)
        policy["source_predictions_sha256"][split] = file_hash(path)
        shutil.copy2(source / f"{split}_prompt_predictions.csv", output / f"{split}_prompt_predictions.csv")
    for name in ("history.json", "experiment_plan.json"):
        shutil.copy2(source / name, output / name)
    plan_path = output / "experiment_plan.json"
    plan = json.loads(plan_path.read_text())
    plan["original_training_threshold"] = 0.5
    plan["current_evaluation_threshold"] = PROMPT_THRESHOLD
    plan["evaluation_revision"] = policy["scope"]
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    metrics["decision_policy"] = policy
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (output / "threshold_policy.json").write_text(json.dumps(policy, indent=2) + "\n")
    print(json.dumps(metrics["test"]["prompt_model"]["classification"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    evaluate(args.project, args.output)
