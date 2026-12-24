"""Portable training entry points."""
import argparse
from pathlib import Path


def main(argv=None):
    from . import cache_latents
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cache_latents.arguments(commands.add_parser("cache-latents"))
    fit = commands.add_parser("train-lora")
    fit.add_argument("--config", required=True)
    fit.add_argument("--resume", type=Path)
    for name in ("resources", "model-dir", "checkpoint", "cache", "output", "device", "eval-input"):
        fit.add_argument("--" + name)
    for name in ("eval-every", "steps", "save-every", "lora-rank", "blocks-to-swap", "quant-groupsize", "warmup"):
        fit.add_argument("--" + name, type=int)
    for name in ("precision", "base-quant", "optimizer", "activation-offload-dtype"):
        fit.add_argument("--" + name)
    for name in ("activation-offload", "block-swap-h2d-only", "gradient-checkpointing"):
        fit.add_argument("--" + name, action=argparse.BooleanOptionalAction)
    fit.add_argument("--lr", type=float)
    fit.add_argument("--train_patch_emb", action="store_true", default=None)
    export = commands.add_parser("export-merged")
    export.add_argument("--checkpoint", required=True)
    export.add_argument("--lora_path", required=True)
    export.add_argument("--lora_scale", type=float, default=1.)
    export.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "cache-latents":
        cache_latents.cache(args)
    elif args.command == "train-lora":
        from .config import TrainConfig
        from .trainer import train
        overrides = {k: v for k, v in vars(args).items() if k not in ("config", "resume", "command")}
        train(TrainConfig.read(args.config, **overrides), args.resume)
    else:
        from safetensors import safe_open
        from safetensors.torch import save_file
        from matrix_game.inference.loading import load_dit_state_dict
        from .lora import merge_lora_into_state_dict
        if args.output.exists() or args.output.suffix != ".safetensors":
            parser.error("Choose a new .safetensors file")
        prefix = ""
        if args.checkpoint.endswith(".safetensors"):
            with safe_open(args.checkpoint, framework="pt", device="cpu") as f:
                keys = list(f.keys())
            for cand in ("pipe.dit.", "dit.", "model."):
                if keys and all(k.startswith(cand) for k in keys):
                    prefix = cand
                    break
        base, _ = load_dit_state_dict(args.checkpoint)
        merged = merge_lora_into_state_dict(base, args.lora_path, args.lora_scale)
        if prefix:
            merged = {prefix + k: v for k, v in merged.items()}
        args.output.parent.mkdir(exist_ok=True, parents=True)
        save_file(merged, str(args.output))


if __name__ == "__main__":
    main()
