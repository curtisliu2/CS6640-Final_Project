"""Benchmark resident prompt/MLP/CNN prediction and fresh-JVM A* on saved test scenes."""
import os
import sys
sys.dont_write_bytecode = True
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import csv
import json
from pathlib import Path
import random
from statistics import mean, median
import subprocess
import tempfile
from time import perf_counter


def summarize(values):
    return {"mean_seconds": mean(values), "median_seconds": median(values),
            "repetitions": len(values), "raw_seconds": values}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    project = args.project.resolve()
    output = args.output or project / "results/runtime_comparison.json"
    clone = project.parent / "MarioDiffusion Clone"
    sys.path.insert(0, str(project / "scripts"))
    import torch
    from prepare_dataset import load_prepared, record_id, layout_key
    from test_pipeline import parse_playable
    from train_mlp import make_model, encode_tiles
    from train_cnn import make_cnn
    from train_prompt import make_prompt_model, pool_embeddings

    torch.set_num_threads(1)
    torch.manual_seed(6640)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    splits, _ = load_prepared(project / "data/main_v2_prepared")
    unique = {}
    for row in splits["test"]:
        unique.setdefault(layout_key(row), row)
    rows = random.Random(6640).sample(list(unique.values()), 10)
    run_paths = {"prompt": "outputs/prompt_baseline", "mlp_small_expanded": "outputs/mlp_data_comparison/selected_architecture",
                 "cnn": "outputs/cnn_baseline/run"}
    checkpoints, saved_scores, loading = {}, {}, {}
    for key, relative in run_paths.items():
        start = perf_counter()
        checkpoints[key] = torch.load(project / relative / "best_model.pt", map_location="cpu", weights_only=True)
        loading[key] = perf_counter() - start
        with (project / relative / "test_predictions.csv").open(newline="") as handle:
            saved_scores[key] = {r["record_id"]: float(r["playable_score"]) for r in csv.DictReader(handle)}

    sys.path.insert(0, str(clone))
    from models.text_model import TransformerModel, encode_token_captions
    encoder_path = Path(checkpoints["prompt"]["encoder"]["local_path"])
    if not encoder_path.is_dir():
        from huggingface_hub import snapshot_download
        encoder_path = Path(snapshot_download("schrum2/MarioDiffusion-MLM-regular0",
            revision="21b0f3e1897322d426a3d9bacea166c06a8fddf4", local_files_only=True))

    report = {"sample_size": 10, "sampling_seed": 6640,
              "sampling_policy": "Uniform sample of distinct evaluated bottom-15-row test layouts; no outcome filtering",
              "thresholds": {"prompt": 0.836, "mlp_small_expanded": 0.5, "cnn": 0.5},
              "timing_policy": "Batch one, resident models; prompt includes tokenization, frozen encoder, pooling, head, and score retrieval; tiles include one-hot encoding, transfer, network, and score retrieval. A* includes text conversion, file writing, fresh JVM, simulation, parsing, and shutdown. Loading excluded and reported separately.",
              "torch": torch.__version__, "cpu_threads": 1,
              "checkpoint_loading_seconds": loading, "setup": {},
              "levels": [{"record_id": record_id(r), "prompt": r["prompt"], "level": r["level"],
                          "historical_label": r["playable"], "models": {}, "astar_runs": []} for r in rows]}

    def save():
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        for key in ("prompt", "mlp_small_expanded", "cnn"):
            start = perf_counter()
            if key == "prompt":
                model = make_prompt_model(checkpoints[key]["embedding_dim"])
                encoder = TransformerModel.from_pretrained(str(encoder_path), subfolder="text_encoder").to(device)
                encoder.requires_grad_(False).eval()
            elif key == "cnn":
                model = make_cnn()
            else:
                config = json.loads((project / run_paths[key] / "config.json").read_text())
                model = make_model(tuple(config["hidden_sizes"]), config["dropout"])
            model.load_state_dict(checkpoints[key]["state_dict"])
            model.to(device).eval()
            if device == "cuda":
                torch.cuda.synchronize()
            setup_seconds = perf_counter() - start

            def predict_once(row):
                with torch.inference_mode():
                    if key == "prompt":
                        tokens = encode_token_captions([row["prompt"]], encoder.tokenizer,
                                                       encoder.max_seq_length, device=device)
                        inputs = pool_embeddings(encoder.get_embeddings(tokens), tokens,
                                                 encoder.tokenizer.token_to_id["[PAD]"])
                    else:
                        inputs, _ = encode_tiles([row])
                        inputs = inputs.to(device)
                    score = model(inputs).sigmoid().item()
                    label = int(score >= report["thresholds"][key])
                    return score, label

            start = perf_counter()
            predict_once(rows[0])
            first_seconds = perf_counter() - start
            for _ in range(20):
                for row in rows:
                    predict_once(row)
            measurements = [[] for _ in rows]
            scores = [None] * len(rows)
            labels = [None] * len(rows)
            for _ in range(100):
                for i, row in enumerate(rows):
                    start = perf_counter()
                    scores[i], labels[i] = predict_once(row)
                    measurements[i].append(perf_counter() - start)
            for i, row in enumerate(rows):
                if abs(scores[i] - saved_scores[key][record_id(row)]) > 1e-5:
                    raise ValueError(f"Benchmark prediction differs from saved scores: {key}/{record_id(row)}")
                report["levels"][i]["models"].setdefault(key, {})[device] = {
                    **summarize(measurements[i]), "score": scores[i], "predicted_label": labels[i]}
            report["setup"][f"{key}/{device}"] = {"setup_seconds": setup_seconds,
                "first_prediction_seconds": first_seconds, "warmups_per_level": 20,
                "device_name": torch.cuda.get_device_name() if device == "cuda" else "CPU"}
            save()
            print(f"{key}/{device}: {mean(mean(v) for v in measurements)*1000:.4f} ms", flush=True)
            del model
            if key == "prompt":
                del encoder

    chars = sorted(json.loads((clone / "datasets/smb.json").read_text())["tiles"])
    for repeat in range(3):
        for i, row in enumerate(rows):
            with tempfile.TemporaryDirectory(prefix="mario_benchmark_") as folder:
                start = perf_counter()
                lines = ["".join(chars[t] for t in line) for line in row["level"][-15:]]
                level_file = Path(folder) / "scene.txt"
                level_file.write_text("\n".join(lines), encoding="ascii")
                process = subprocess.run(["java", "-jar", str(clone / "NESMarioEval.jar"),
                    "astar", str(level_file), "norender"], cwd=clone, capture_output=True, text=True, timeout=120)
                raw = process.stdout + process.stderr
                playable = parse_playable(raw)
                result = {"seconds": perf_counter()-start, "playable": playable,
                          "returncode": process.returncode, "output": raw}
                report["levels"][i]["astar_runs"].append(result)
                save()
                print(f"A* {repeat+1}/3 level {i+1}/10: {result['seconds']:.3f}s", flush=True)
    astar_mean = mean(mean(x["seconds"] for x in e["astar_runs"]) for e in report["levels"])
    summary = {"astar_mean_seconds": astar_mean, "models": {},
               "astar_inconsistent_levels": 0, "astar_nonzero_exit_count": 0}
    for entry in report["levels"]:
        outcomes = [x["playable"] for x in entry["astar_runs"]]
        entry["astar_majority_label"] = int(sum(outcomes) >= 2)
        summary["astar_inconsistent_levels"] += int(len(set(outcomes)) != 1)
        summary["astar_nonzero_exit_count"] += sum(x["returncode"] != 0 for x in entry["astar_runs"])
    for key in run_paths:
        summary["models"][key] = {}
        for device in report["levels"][0]["models"][key]:
            average = mean(e["models"][key][device]["mean_seconds"] for e in report["levels"])
            summary["models"][key][device] = {"mean_seconds": average,
                "astar_over_model_ratio": astar_mean / average,
                "agreement_with_astar_count": sum(e["models"][key][device]["predicted_label"] == e["astar_majority_label"] for e in report["levels"])}
    report["summary"] = summary
    save()
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
