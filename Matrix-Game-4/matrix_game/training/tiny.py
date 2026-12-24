"""Make a local, random checkpoint with the same I/O geometry as the release."""
import json

import torch
from safetensors.torch import save_file
from matrix_game.inference.wrappers import FUN5B_CONTROL_CONFIG, CausalWanModel


def write_base(directory, **overrides):
    cfg = dict(FUN5B_CONTROL_CONFIG, **overrides)
    (directory / "config.json").write_text(json.dumps(cfg))
    model = CausalWanModel(**cfg)
    # The stock zero head would block every gradient to a frozen backbone.
    torch.nn.init.orthogonal_(model.head.head.weight)
    path = directory / "base.safetensors"
    save_file(model.state_dict(), str(path))
    return str(path)
