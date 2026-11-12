"""Generate one Mario scene and label it with the repository's A* agent."""

import argparse
import json
from pathlib import Path
import shutil
import sys


REPO_ROOT = Path(__file__).resolve().parents[1] / "MarioDiffusion Clone"
# Upstream modules use imports relative to the MarioDiffusion repository root.
sys.path.insert(0, str(REPO_ROOT))


def parse_playable(output):
    """Require a completion metric; a Java/import failure is not label zero."""
    values = []
    for line in output.splitlines():
        key, separator, value = line.partition(":")
        if separator and key.strip() == "beaten":
            values.append(value.strip().lower())
    if len(values) != 1 or values[0] not in ("true", "false"):
        raise RuntimeError(f"A* did not return one valid beaten metric:\n{output}")
    return int(values[0] == "true")


def load_pipeline(model_path, device="auto"):
    """Load once; callers can reuse this pipeline for many scenes."""
    if shutil.which("java") is None:
        raise RuntimeError("Java is required: install a runtime and put java on PATH.")
    jar_path = REPO_ROOT / "NESMarioEval.jar"
    if not jar_path.is_file():
        raise FileNotFoundError(jar_path)

    import torch
    from models.pipeline_loader import get_pipeline
    from models.text_diffusion_pipeline import TextConditionalDDPMPipeline

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}; model: {model_path}", flush=True)
    pipe = get_pipeline(model_path).to(device)
    if not isinstance(pipe, TextConditionalDDPMPipeline):
        raise ValueError("Use a text-conditional Mario diffusion checkpoint.")
    return pipe


def generate_and_evaluate(prompt, model_path, seed=1, steps=30, device="auto",
                          pipe=None, verbose=True):
    """Return one labeled scene; optionally reuse an already loaded pipeline."""
    import torch
    from captions.util import extract_tileset
    from level_dataset import convert_to_level_format
    from util import common_settings
    from util.sampler import CustomSimulator, scene_to_ascii

    if pipe is None:
        pipe = load_pipeline(model_path, device)
    device = str(pipe.device)
    jar_path = REPO_ROOT / "NESMarioEval.jar"
    generator = torch.Generator(device=device).manual_seed(seed)
    samples = pipe(
        caption=prompt,
        height=16,
        width=16,
        batch_size=1,
        generator=generator,
        num_inference_steps=steps,
        guidance_scale=common_settings.GUIDANCE_SCALE,
        output_type="tensor",
        show_progress_bar=verbose,
    ).images
    # 'images' contains tile probabilities, not rendered pixels or hard one-hot data.
    if tuple(samples.shape) != (1, 13, 16, 16):
        raise ValueError(f"Expected Mario output (1, 13, 16, 16), got {samples.shape}")
    level = convert_to_level_format(samples)[0]
    one_hot = torch.nn.functional.one_hot(
        torch.as_tensor(level, dtype=torch.long), num_classes=13
    ).permute(2, 0, 1).float()
    if verbose:
        print(f"Raw tile output: {tuple(samples.shape)}, {samples.dtype}")
        print(f"Tile IDs: {level.shape}, {level.dtype}; range {level.min()}..{level.max()}")
        print(f"One-hot input: {tuple(one_hot.shape)}, {one_hot.dtype}")
        print(level)

    _, id_to_char, _, _ = extract_tileset(str(REPO_ROOT / common_settings.MARIO_TILESET))
    # Match astar_metrics: evaluate only the bottom 15 rows. Keep level intact.
    ascii_level = scene_to_ascii(level.tolist(), id_to_char, shorten=True)
    if verbose:
        print(f"A* input: {len(ascii_level)}x{len(ascii_level[0])}", flush=True)
    simulator = CustomSimulator(ascii_level, jar_path=str(jar_path))
    output = simulator.astar(render=False)
    if verbose:
        print(output)
    playable = parse_playable(output)
    return {
        "prompt": prompt,
        "level": level,
        "one_hot": one_hot,
        "playable": playable,
        "astar_output": output,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default="full floor. one enemy. one pipe.")
    parser.add_argument("--model-path", default="schrum2/MarioDiffusion-MLM-regular0")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--save", type=Path, help="Optional JSON output path")
    args = parser.parse_args()
    result = generate_and_evaluate(
        args.prompt, args.model_path, args.seed, args.steps, args.device
    )
    print(f"prompt = {result['prompt']!r}")
    print(f"playable = {result['playable']}")
    if args.save:
        # IDs reconstruct one-hot inputs exactly; retain metadata for reproducibility.
        record = {key: value for key, value in result.items() if key != "one_hot"}
        record["level"] = result["level"].tolist()
        record.update(model_path=args.model_path, seed=args.seed, steps=args.steps,
                      guidance_scale=7.5, evaluator="NESMarioEval.jar",
                      evaluated_rows="bottom 15 of 16")
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(f"Saved {args.save}")


if __name__ == "__main__":
    main()
