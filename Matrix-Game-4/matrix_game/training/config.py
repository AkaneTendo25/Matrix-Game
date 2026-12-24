import argparse
from dataclasses import dataclass
from pathlib import Path

import yaml

from matrix_game.scenes import add_model_arguments, resolve_model_arguments


def profile(preset, scene="castle", raw_steps=None, raw_first_steps=None):
    parser = argparse.ArgumentParser()
    add_model_arguments(parser)
    args = parser.parse_args(["--preset", preset, "--scene", scene])
    args.steps, args.first_steps = raw_steps, raw_first_steps
    return resolve_model_arguments(args, require_model=False)


def resolve_training_schedule(preset, raw_steps=None, raw_first_steps=None, *, scheduler):
    from matrix_game.inference.rollout import warp_steps
    args = profile(preset, raw_steps=raw_steps, raw_first_steps=raw_first_steps)
    return warp_steps(scheduler, args.steps), warp_steps(scheduler, args.first_steps)


@dataclass
class TrainConfig:
    scene: str = "castle"
    preset: str = "quality"
    mode: str = "distilled_steps"
    raw_steps: list | None = None
    raw_first_steps: list | None = None
    sink_mode: str | None = None
    sink_rope_mode: str | None = None
    control_backend: str | None = None
    tf_crop: bool | None = None
    prediction: str = "x0"
    aux_loss: str = "huber"
    aux_weight: float = 0.
    precision: str = "auto"
    base_quant: str = "none"
    quant_groupsize: int = 256
    blocks_to_swap: int = 0
    block_swap_h2d_only: bool = True
    activation_offload: bool = False
    activation_offload_dtype: str = "none"
    gradient_checkpointing: bool = True
    device: str = "auto"
    seed: int = 42
    steps: int = 1000
    warmup: int = 0
    lr: float = 0.0001
    lora_rank: int = 8
    lora_alpha: float = 8.
    train_patch_emb: bool = False
    gradient_accumulation: int = 1
    optimizer: str = "adamw"
    save_every: int = 100
    eval_every: int = 0
    eval_input: str | None = None
    resources: str = "resources"
    checkpoint: str | None = None
    model_dir: str | None = None
    cache: str = "cache"
    output: str = "runs/lora"
    synthetic: dict | None = None

    def __post_init__(self):
        args = profile(self.preset, self.scene)
        self.vae_backend = args.vae_backend
        self.sink_mode = self.sink_mode or args.sink_mode
        self.sink_rope_mode = self.sink_rope_mode or args.sink_rope_mode
        if (self.sink_mode, self.sink_rope_mode) != (args.sink_mode, args.sink_rope_mode):
            raise ValueError("Sink policy must match scene")
        if self.tf_crop is None:
            self.tf_crop = self.sink_mode == "first_frame"
        if self.sink_mode == "first_frame" and not self.tf_crop:
            raise ValueError("first_frame sink_mode requires tf_crop=True")
        if self.mode not in ("distilled_steps", "continuous_flow") or self.prediction not in ("x0", "velocity"):
            raise ValueError("Invalid mode or prediction")
        if self.base_quant not in ("none", "int8", "int8_convrot"):
            raise ValueError("Invalid base_quant")
        size = self.quant_groupsize
        if type(size) is not int or size < 1 or size & (size - 1):
            raise ValueError("quant_groupsize must be a positive power of two")
        if type(self.blocks_to_swap) is not int or not 0 <= self.blocks_to_swap <= (self.synthetic or {}).get("num_layers", 30):
            raise ValueError("Invalid blocks_to_swap")
        if self.activation_offload_dtype not in ("none", "fp8_e4m3"):
            raise ValueError("Invalid activation_offload_dtype")
        if not all(isinstance(v, bool) for v in (self.activation_offload, self.gradient_checkpointing,
                                                self.block_swap_h2d_only)):
            raise ValueError("Expected boolean memory options")
        if self.precision not in ("auto", "fp16", "bf16", "fp32") or self.optimizer not in ("adamw", "adamw8bit"):
            raise ValueError("Invalid precision or optimizer")
        if self.aux_loss not in ("l1", "huber") or self.aux_weight < 0:
            raise ValueError("Invalid auxiliary loss")
        for grid in (self.raw_steps, self.raw_first_steps):
            if grid is not None and (not grid or grid[0] != 1000 or grid[-1] < 0
                                     or any(a <= b for a, b in zip(grid, grid[1:]))):
                raise ValueError("Steps must decrease from 1000 down to at least zero")
        if min(self.steps, self.gradient_accumulation, self.save_every) < 1 or not 0 <= self.warmup < self.steps:
            raise ValueError("Invalid training intervals")
        if self.eval_every and (self.synthetic or not self.eval_input):
            raise ValueError("Evaluation requires a real checkpoint and eval_input")

    @classmethod
    def read(cls, path, **overrides):
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        data.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**data)
