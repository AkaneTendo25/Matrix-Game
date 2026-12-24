"""Frozen rowwise INT8 with optional orthogonal block rotation, pure PyTorch."""
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F


@lru_cache(maxsize=16)
def _hadamard(size, device, dtype):
    # Regular H4 from ConvRot preserves a constant activation. For odd
    # powers of two, include a single Sylvester H2 factor.
    h4 = torch.ones(4, 4) - 2 * torch.eye(4).flip(1)
    h = torch.ones(1, 1)
    while len(h) * 4 <= size:
        h = torch.kron(h, h4)
    if len(h) < size:
        h = torch.kron(h, torch.tensor([[1., 1.], [1., -1.]]))
    return (h / size**.5).to(device, dtype)


def rotate(x, size):
    if not size:
        return x
    h = _hadamard(size, x.device, x.dtype)
    return (x.reshape(-1, size) @ h).reshape_as(x)


def dequant(weight, scale, dtype):
    return weight.to(dtype).mul_(scale.to(dtype))


class _FrozenLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, scale, bias, size):
        ctx.save_for_backward(weight, scale)
        ctx.size = size
        return F.linear(rotate(x, size), dequant(weight, scale, x.dtype), bias)

    @staticmethod
    def backward(ctx, grad):
        weight, scale = ctx.saved_tensors
        dx = grad @ dequant(weight, scale, grad.dtype)
        return rotate(dx, ctx.size), None, None, None, None


class Int8Linear(nn.Module):
    @torch.no_grad()
    def __init__(self, layer, groupsize=0, *, weight=None, bias=None):
        super().__init__()
        if weight is None:
            self.in_features, self.out_features = layer.in_features, layer.out_features
            weight = layer.weight
            bias = layer.bias
        else:
            self.out_features, self.in_features = weight.shape
        self.groupsize = groupsize if groupsize and not self.in_features % groupsize else 0
        w = rotate(weight.float(), self.groupsize)
        scale = w.abs().amax(dim=1, keepdim=True).clamp_min_(1e-12).div_(127)
        self.register_buffer("weight", (w / scale).round_().clamp_(-127, 127).to(torch.int8))
        self.register_buffer("scale_weight", scale)
        self.register_buffer("bias", None if bias is None else bias.detach())

    def forward(self, x):
        return _FrozenLinear.apply(x, self.weight, self.scale_weight, self.bias, self.groupsize)


def quantize_blocks(model, mode, groupsize):
    if mode == "none":
        return
    size = groupsize if mode == "int8_convrot" else 0
    for block in model.blocks:
        for name, layer in list(block.named_modules()):
            if isinstance(layer, nn.Linear) and not layer.weight.requires_grad:
                block.set_submodule(name, Int8Linear(layer, size))


@torch.no_grad()
def load_quantized_dit(wrapper, checkpoint, dtype, mode, groupsize):
    """Stream safetensors directly into CPU Int8Linear blocks to bound host RAM."""
    import gc
    from safetensors import safe_open
    from matrix_game.inference.loading import _STRIP_INNER
    from matrix_game.inference.wrappers import IGNORED_KEY_PREFIXES

    size = groupsize if mode == "int8_convrot" else 0
    model = wrapper.model
    block_linears = {
        f"blocks.{i}.{name}": (block, name)
        for i, block in enumerate(model.blocks)
        for name, mod in block.named_modules()
        if isinstance(mod, nn.Linear)
    }

    with safe_open(str(checkpoint), framework="pt", device="cpu") as f:
        raw_keys = list(f.keys())
        cleaned = {}
        for rk in raw_keys:
            k = rk
            for s in _STRIP_INNER:
                k = k.replace(s, "")
            cleaned[k] = rk
        for prefix in ("pipe.dit.", "dit.", "model."):
            if cleaned and all(k.startswith(prefix) for k in cleaned):
                cleaned = {k[len(prefix):]: rk for k, rk in cleaned.items()}

        quantized_stems = set()
        rest_sd = {}
        for k, rk in cleaned.items():
            if k.startswith(IGNORED_KEY_PREFIXES):
                continue
            if k.endswith(".weight") and k[:-7] in block_linears:
                stem = k[:-7]
                block, name = block_linears[stem]
                orig = block.get_submodule(name)
                w = f.get_tensor(rk)
                if tuple(w.shape) != tuple(orig.weight.shape):
                    raise RuntimeError(
                        f"Shape mismatch for {stem}.weight in {checkpoint}: "
                        f"got {tuple(w.shape)}, expected {tuple(orig.weight.shape)}"
                    )
                bias_rk = cleaned.get(stem + ".bias")
                if (bias_rk is not None) != (orig.bias is not None):
                    state = "unexpected" if bias_rk is not None else "missing"
                    raise RuntimeError(f"Bias {state} for {stem} in {checkpoint}")
                b = None
                if bias_rk is not None:
                    b = f.get_tensor(bias_rk).to(dtype)
                    if tuple(b.shape) != tuple(orig.bias.shape):
                        raise RuntimeError(
                            f"Shape mismatch for {stem}.bias in {checkpoint}: "
                            f"got {tuple(b.shape)}, expected {tuple(orig.bias.shape)}"
                        )
                block.set_submodule(name, Int8Linear(None, size, weight=w, bias=b))
                del w, b
                quantized_stems.add(stem)
            elif k.endswith(".bias") and k[:-5] in block_linears:
                continue
            else:
                rest_sd[k] = f.get_tensor(rk).to(dtype)

        if len(quantized_stems) != len(block_linears):
            missing_q = sorted(set(block_linears) - quantized_stems)
            raise RuntimeError(f"Missing block Linear weights in {checkpoint}: {missing_q[:5]}")
        missing, unexpected = model.load_state_dict(rest_sd, strict=False, assign=True)
        # Filter out buffers already populated inside Int8Linear modules
        missing = [m for m in missing if not any(m.startswith(s + ".") for s in quantized_stems)]
        if missing or unexpected:
            raise RuntimeError(f"{checkpoint} mismatch: missing {missing[:5]}, unexpected {unexpected[:5]}")
    del rest_sd
    gc.collect()
    model.eval()
    return wrapper
