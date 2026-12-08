"""Predict success probability from a prompt without generating a Mario scene."""

import argparse
from pathlib import Path

from train_prompt import PROJECT, PROMPT_THRESHOLD, encode_prompts, make_prompt_model
import torch


def predict_prompt(prompt, checkpoint, device="cpu", encoder_path=None):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    features, encoder = encode_prompts([prompt], device, encoder_path)
    for key in ("files_sha256", "upstream_code_sha256", "embedding_dim", "policy"):
        if encoder[key] != saved["encoder"][key]:
            raise ValueError(f"Encoder differs from the training checkpoint: {key}")
    model = make_prompt_model(saved["embedding_dim"]).to(device)
    model.load_state_dict(saved["state_dict"])
    model.eval()
    with torch.inference_mode():
        probability = float(model(features.to(device)).sigmoid().item())
    return {"prompt": prompt, "predicted_playability_probability": probability,
            "threshold": PROMPT_THRESHOLD, "predicted_label": int(probability >= PROMPT_THRESHOLD)}


def main():
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--checkpoint", type=Path, default=PROJECT / "outputs/prompt_baseline/best_model.pt")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--encoder-path", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    print(json.dumps(predict_prompt(args.prompt, args.checkpoint, args.device, args.encoder_path), indent=2))


if __name__ == "__main__":
    main()
