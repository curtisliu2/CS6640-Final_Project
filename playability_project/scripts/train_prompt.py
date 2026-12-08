"""Predict A* success probability from text using a frozen Mario MLM encoder."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys

# Shared import sets the deterministic CUDA environment before torch loads.
from train_mlp import classification_metrics, predict, write_predictions
from prepare_dataset import file_hash, load_prepared, record_id
import numpy as np
import torch
from torch import nn
from sklearn.metrics import brier_score_loss, log_loss

PROJECT = Path(__file__).resolve().parents[1]
CLONE = PROJECT.parent / "MarioDiffusion Clone"
PROMPT_THRESHOLD = 0.836
ENCODER_ID = "schrum2/MarioDiffusion-MLM-regular0"
ENCODER_REVISION = "21b0f3e1897322d426a3d9bacea166c06a8fddf4"
SETTINGS = ("model_path", "steps", "guidance_scale", "caption_method", "device",
            "actual_device", "evaluator", "evaluated_rows")


def content_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def group_draws(rows):
    """One vote per prompt/seed/settings draw; retain aliases for auditing."""
    draws = {}
    for row in rows:
        key = (row["prompt"], row["seed"], *(row.get(k) for k in SETTINGS))
        if key in draws:
            previous = draws[key][0]
            if (previous["playable"], previous["layout_sha256"]) != (row["playable"], row["layout_sha256"]):
                raise ValueError("Repeated generation input has conflicting layout or outcome")
            draws[key].append(row)
        else:
            draws[key] = [row]
    groups = defaultdict(list)
    for aliases in draws.values():
        groups[aliases[0]["prompt"]].append(aliases)
    return [{"prompt": text, "draws": len(items),
             "playable_rate": sum(v[0]["playable"] for v in items) / len(items),
             "draw_record_ids": [[record_id(r) for r in v] for v in items]}
            for text, items in groups.items()]


def audit_splits(splits):
    """Require the same generation settings and disjoint actual input texts."""
    settings = {tuple(r.get(k) for k in SETTINGS) for rows in splits.values() for r in rows}
    if len(settings) != 1:
        raise ValueError("Prompt-only probability targets require fixed generation/evaluation settings")
    seen = set()
    for rows in splits.values():
        texts = {r["prompt"].lower().strip() for r in rows}
        if seen & texts:
            raise ValueError("Prompt text appears in multiple splits")
        seen |= texts
    return dict(zip(SETTINGS, next(iter(settings))))


def pool_embeddings(states, token_ids, pad_id):
    """Mean of non-PAD contextual outputs, followed by L2 normalization."""
    mask = token_ids.ne(pad_id).unsqueeze(-1)
    if not mask.any(dim=1).all():
        raise ValueError("Empty prompts are not supported")
    means = (states * mask).sum(1) / mask.sum(1)
    return torch.nn.functional.normalize(means, dim=1)


def encode_prompts(texts, device, encoder_path=None):
    """Load only the existing MLM text encoder, with no diffusion UNet."""
    from huggingface_hub import snapshot_download
    sys.path.insert(0, str(CLONE))
    from models.text_model import TransformerModel, encode_token_captions

    root = Path(encoder_path) if encoder_path else Path(snapshot_download(
        ENCODER_ID, revision=ENCODER_REVISION, local_files_only=True))
    files = [root / "text_encoder" / name for name in ("config.json", "model.safetensors", "tokenizer.pkl")]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    encoder = TransformerModel.from_pretrained(str(root), subfolder="text_encoder").to(device)
    encoder.requires_grad_(False).eval()
    features = []
    with torch.inference_mode():
        for start in range(0, len(texts), 64):
            ids = encode_token_captions(texts[start:start + 64], encoder.tokenizer,
                                        encoder.max_seq_length, device=device)
            features.append(pool_embeddings(encoder.get_embeddings(ids), ids,
                                            encoder.tokenizer.token_to_id["[PAD]"]).cpu())
    metadata = {"repo_id": ENCODER_ID, "revision": ENCODER_REVISION if encoder_path is None else None,
                "local_path": str(root), "files_sha256": {p.name: file_hash(p) for p in files},
                "upstream_code_sha256": {name: file_hash(CLONE / name) for name in ("models/text_model.py", "tokenizer.py")},
                "embedding_dim": encoder.embedding_dim, "max_seq_length": encoder.max_seq_length,
                "policy": "Frozen eval mode. Upstream transformer retains its original padding behavior; only pooling excludes PAD outputs. L2-normalized mean."}
    return torch.cat(features), metadata


def make_prompt_model(width=128):
    return nn.Sequential(nn.Linear(width, 64), nn.ReLU(), nn.Dropout(0.2),
                         nn.Linear(64, 16), nn.ReLU(), nn.Dropout(0.2), nn.Linear(16, 1))


def draw_weighted_loss(logits, targets, counts):
    # Exactly the BCE objective of all distinct binary draws, aggregated by text.
    losses = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    return (losses * counts).sum() / counts.sum()


def probability_metrics(rows, scores):
    labels = [r["playable"] for r in rows]
    by_text = defaultdict(list)
    for row, score in zip(rows, scores):
        by_text[row["prompt"]].append((row["playable"], float(score)))
    prompt_errors = [np.mean([s for _, s in v]) - np.mean([y for y, _ in v]) for v in by_text.values()]
    return {"brier_score": float(brier_score_loss(labels, scores)),
            "log_loss": float(log_loss(labels, scores, labels=[0, 1])),
            "prompt_rate_mae": float(np.mean(np.abs(prompt_errors))),
            "prompt_rate_rmse": float(np.sqrt(np.mean(np.square(prompt_errors)))),
            "distinct_texts": len(by_text), "classification": classification_metrics(labels, scores, threshold=PROMPT_THRESHOLD)}


def save_plots(history, rows, scores, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.calibration import calibration_curve
    fig, ax = plt.subplots(figsize=(6, 4))
    for key, label in (("train_log_loss", "Train (eval mode)"), ("validation_log_loss", "Validation")):
        ax.plot([r["epoch"] for r in history], [r[key] for r in history], label=label)
    ax.set(xlabel="Epoch", ylabel="Unweighted binary log loss")
    ax.legend(); fig.tight_layout(); fig.savefig(directory / "learning_curves.png", dpi=160); plt.close(fig)
    fraction, mean = calibration_curve([r["playable"] for r in rows], scores, n_bins=8, strategy="uniform")
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.plot(mean, fraction, "o-", label="Prompt predictor")
    ax.set(xlabel="Predicted success probability", ylabel="Observed A* success fraction",
           xlim=(0, 1), ylim=(0, 1), title="Test calibration (scene-weighted)")
    ax.legend(); fig.tight_layout(); fig.savefig(directory / "test_calibration.png", dpi=160); plt.close(fig)


def run_prompt(prepared_dir, output_dir, device="auto", seed=6640, epochs=200, patience=20, encoder_path=None):
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Use a new empty output directory; previous experiments are preserved")
    splits, manifest = load_prepared(prepared_dir)
    settings = audit_splits(splits)
    groups = {name: group_draws(rows) for name, rows in splits.items()}
    heldout_hashes = {name: content_hash(splits[name]) for name in ("validation", "test")}
    plan = {"threshold": PROMPT_THRESHOLD, "seed": seed, "epochs_max": epochs, "patience": patience,
            "architecture": "Frozen Mario MLM -> non-PAD mean/L2 (128) -> Dense64/ReLU/Dropout0.2 -> Dense16/ReLU/Dropout0.2 -> 1 logit",
            "optimizer": "Adam", "learning_rate": 0.001, "weight_decay": 0.0001,
            "batch_policy": "Full batch over distinct training texts, weighted by unique draw count",
            "loss": "Unweighted BCE over unique generation draws (aggregate fractional targets)",
            "checkpoint_policy": "Minimum validation scene log loss; no test-based tuning; classification threshold fixed at 0.836 by user; original baseline used 0.5",
            "encoder_id": ENCODER_ID, "encoder_revision": ENCODER_REVISION,
            "data_policy": "Collapse repeated prompt/seed/settings draws; preserve different seeds even when layouts match. Held-out scenes unchanged.",
            "generation_settings": settings, "heldout_hashes": heldout_hashes,
            "cleaned_sha256": manifest["cleaned_sha256"], "splits_sha256": manifest["splits_sha256"],
            "source_inputs": manifest.get("source_inputs"), "code_sha256": file_hash(Path(__file__)),
            "splits": {name: {"raw_scenes": len(splits[name]), "distinct_texts": len(v),
                                "unique_draws": sum(g["draws"] for g in v)} for name, v in groups.items()}}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "experiment_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    (output_dir / "prompt_draw_audit.json").write_text(json.dumps(groups, indent=2) + "\n")
    shutil.copy2(Path(__file__), output_dir / "train_prompt_snapshot.py")
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else "cpu" if device == "auto" else device)
    texts = list(dict.fromkeys(g["prompt"] for v in groups.values() for g in v))
    features, encoder_metadata = encode_prompts(texts, device, encoder_path)
    torch.save({"texts": texts, "features": features, "encoder": encoder_metadata}, output_dir / "embeddings.pt")
    index = {text: i for i, text in enumerate(texts)}
    def inputs(rows):
        return features[[index[r["prompt"]] for r in rows]]
    train = groups["train"]
    x = inputs(train).to(device)
    y = torch.tensor([g["playable_rate"] for g in train], device=device)
    counts = torch.tensor([g["draws"] for g in train], dtype=torch.float32, device=device)
    val_x = inputs(splits["validation"])
    val_y = [r["playable"] for r in splits["validation"]]
    # Re-seed so head initialization does not depend on encoder construction.
    torch.manual_seed(seed)
    model = make_prompt_model(features.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)
    history, best, best_epoch = [], float("inf"), 0
    for epoch in range(1, epochs + 1):
        model.train(); optimizer.zero_grad()
        loss = draw_weighted_loss(model(x).squeeze(1), y, counts)
        loss.backward(); optimizer.step()
        model.eval()
        with torch.inference_mode():
            train_loss = float(draw_weighted_loss(model(x).squeeze(1), y, counts))
        val_scores = predict(model, val_x, device)
        val_loss = float(log_loss(val_y, val_scores, labels=[0, 1]))
        history.append({"epoch": epoch, "train_log_loss": train_loss, "validation_log_loss": val_loss})
        if val_loss < best:
            best, best_epoch = val_loss, epoch
            torch.save({"state_dict": model.state_dict(), "embedding_dim": features.shape[1],
                        "encoder": encoder_metadata, "epoch": epoch, "plan": plan}, output_dir / "best_model.pt")
        if epoch == 1 or epoch % 20 == 0:
            print(f"Epoch {epoch}: train log loss={train_loss:.4f}; validation={val_loss:.4f}", flush=True)
        if epoch - best_epoch >= patience:
            break
    model.load_state_dict(torch.load(output_dir / "best_model.pt", map_location=device, weights_only=False)["state_dict"])
    prior = float((y * counts).sum() / counts.sum())
    metrics = {"threshold": PROMPT_THRESHOLD, "best_epoch": best_epoch, "stopped_epoch": epoch,
               "trainable_parameters": sum(p.numel() for p in model.parameters()),
               "training_playable_prior": prior, "device": str(device),
               "versions": {"torch": torch.__version__, "numpy": np.__version__},
               "encoder": encoder_metadata}
    for name in ("validation", "test"):
        if content_hash(splits[name]) != heldout_hashes[name]:
            raise ValueError("Held-out data changed during training")
        rows = splits[name]
        scores = predict(model, inputs(rows), device)
        metrics[name] = {"prompt_model": probability_metrics(rows, scores),
                         "training_prior_baseline": probability_metrics(rows, np.full(len(rows), prior))}
        write_predictions(output_dir / f"{name}_predictions.csv", rows, scores, threshold=PROMPT_THRESHOLD)
        with (output_dir / f"{name}_prompt_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["prompt", "draws", "observed_playable_rate", "predicted_probability"])
            writer.writeheader()
            for g in groups[name]:
                score = next(float(s) for r, s in zip(rows, scores) if r["prompt"] == g["prompt"])
                writer.writerow({"prompt": g["prompt"], "draws": g["draws"], "observed_playable_rate": g["playable_rate"], "predicted_probability": score})
    save_plots(history, splits["test"], scores, output_dir)
    (output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({"best_epoch": best_epoch, "test": metrics["test"]}, indent=2))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, default=PROJECT / "data/main_v3_training_prepared")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "outputs/prompt_baseline")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--encoder-path", type=Path, help="Local Mario model root containing text_encoder/")
    parser.add_argument("--seed", type=int, default=6640)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1:
        parser.error("Epochs and patience must be positive")
    run_prompt(args.prepared_dir, args.output_dir, args.device, args.seed, args.epochs, args.patience, args.encoder_path)


if __name__ == "__main__":
    main()
