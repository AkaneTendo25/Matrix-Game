import re

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

TARGET = re.compile(r"blocks\.\d+\.(?:(?:self|cross)_attn\.[qkvo]|ffn\.[02])")
FORMAT = "matrix_game_lora_v1"


class Adapter(nn.Module):
    def __init__(self, base, rank, alpha, device=None):
        super().__init__()
        self.base = base
        device = device or base.weight.device
        self.lora_down = nn.Linear(base.weight[0].numel(), rank, bias=False, device=device)
        self.lora_up = nn.Linear(rank, len(base.weight), bias=False, device=device)
        nn.init.zeros_(self.lora_up.weight)
        self.register_buffer("alpha", torch.tensor(float(alpha), device=device))

    @property
    def weight(self):
        return self.base.weight

    def forward(self, x):
        y = self.base(x)
        down = self.lora_down.weight.to(x.dtype)
        up = self.lora_up.weight.to(x.dtype)
        if isinstance(self.base, nn.Conv3d):
            z = F.conv3d(x, down.view(-1, *self.weight.shape[1:]), stride=self.base.stride)
            delta = F.conv3d(z, up[:, :, None, None, None])
        else:
            delta = F.linear(F.linear(x, down), up)
        return y + delta * (self.alpha / len(down))


def inject_lora(model, rank=8, alpha=8., train_patch_emb=False, *, device=None):
    if rank <= 0 or any(isinstance(m, Adapter) for m in model.modules()):
        raise ValueError("Invalid rank or model already adapted")
    model.requires_grad_(False)
    for name, layer in list(model.named_modules()):
        if TARGET.fullmatch(name) or (train_patch_emb and name == "patch_embedding"):
            model.set_submodule(name, Adapter(layer, rank, alpha, device))
    return model


def tensors(model):
    result = {}
    for name, layer in model.named_modules():
        if isinstance(layer, Adapter):
            result[name + ".alpha"] = layer.alpha
            result[name + ".lora_down.weight"] = layer.lora_down.weight
            result[name + ".lora_up.weight"] = layer.lora_up.weight
    if not result:
        raise ValueError("No LoRA targets")
    return result


def save_lora(model, path, scene, vae_backend):
    state = tensors(model)
    first = next(m for m in model.modules() if isinstance(m, Adapter))
    save_file({k: v.detach().cpu() for k, v in state.items()}, str(path),
              metadata=dict(format=FORMAT, rank=str(first.lora_down.out_features),
                            alpha=str(first.alpha.item()), scene=scene, vae_backend=vae_backend))


@torch.no_grad()
def load_lora(model, path):
    state, dest = load_file(str(path)), tensors(model)
    if state.keys() != dest.keys() or any(v.shape != dest[k].shape for k, v in state.items()):
        raise ValueError("LoRA targets or ranks differ")
    for k, v in dest.items():
        v.copy_(state[k])


@torch.no_grad()
def merge_lora_into_state_dict(base, path, scale=1.):
    """Return a shallow copy, replacing only adapted tensors."""
    state = load_file(str(path))
    out = base.copy()
    names = [k[:-6] for k in state if k.endswith(".alpha")]
    if not names or len(state) != 3 * len(names):
        raise ValueError("Invalid LoRA state")
    for name in names:
        key = name + ".weight"
        w = base[key]
        down = state[name + ".lora_down.weight"].to(w.device).float()
        up = state[name + ".lora_up.weight"].to(w.device).float()
        if (len(up), down.shape[1]) != (len(w), w[0].numel()):
            raise ValueError(f"Incompatible adapter for {key}")
        factor = scale * state[name + ".alpha"].item() / len(down)
        out[key] = (w.float() + factor * (up @ down).view_as(w)).to(w.dtype)
    return out
