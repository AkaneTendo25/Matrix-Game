import gc
import math
from pathlib import Path
import weakref

import pytest
import torch
from safetensors.torch import load_file

from matrix_game.inference.loader import resolve_dtype
from matrix_game.training.config import TrainConfig
from matrix_game.training.lora import inject_lora, merge_lora_into_state_dict
from matrix_game.training.losses import packed_forward
from matrix_game.training.offload import activation_offload, swap_indices
from matrix_game.training.quant import Int8Linear, rotate
from matrix_game.training.trainer import fixed_batch, train

ROOT = Path(__file__).parents[1] / "configs/training"
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def config(path, **kw):
    return TrainConfig.read(ROOT / "tiny_synthetic.yaml", output=str(path), **kw)


def test_options(monkeypatch):
    assert resolve_dtype(torch.device("cpu")) == torch.float32
    for sm in (7, 8, 9, 12):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (sm, 5))
        assert resolve_dtype(torch.device("cuda")) == (torch.float16 if sm == 7 else torch.bfloat16)
    for kwargs in (dict(quant_groupsize=3), dict(blocks_to_swap=31), dict(activation_offload="false"),
                   dict(base_quant="fp8"), dict(precision="half"), dict(activation_offload_dtype="int8")):
        with pytest.raises(ValueError):
            TrainConfig(**kwargs)
    for path in ROOT.glob("*g.yaml"):
        cfg = TrainConfig.read(path)
        assert cfg.activation_offload and cfg.blocks_to_swap in (4, 12)
        if cfg.scene == "racing":
            assert (cfg.vae_backend, cfg.sink_mode, cfg.sink_rope_mode) == ("taehv", "first_frame", "future")


@pytest.mark.parametrize("size", [0, 64, 256, 512])
def test_quant_math(size):
    torch.manual_seed(17)
    layer = torch.nn.Linear(256, 128).requires_grad_(False)
    q = Int8Linear(layer, size)
    assert q.weight.dtype == torch.int8 and q.scale_weight.dtype == torch.float32
    assert q.weight.nbytes + q.scale_weight.nbytes < .26 * layer.weight.nbytes
    assert q.groupsize == (size if size <= 256 else 0)
    x = torch.randn(2, 9, 256, requires_grad=True)
    torch.testing.assert_close(rotate(rotate(x, q.groupsize), q.groupsize), x)
    if q.groupsize:
        torch.testing.assert_close(rotate(torch.ones(256), size), torch.ones(256))
    dy = torch.randn(2, 9, 128)
    actual, ref = q(x), layer(x)
    for a, b in [(actual, ref), (torch.autograd.grad(actual, x, dy)[0], torch.autograd.grad(ref, x, dy)[0])]:
        assert (a-b).norm() < .015 * b.norm()


@pytest.mark.parametrize("mode", ["int8", "int8_convrot"])
def test_quant_training(tmp_path, mode):
    wrapper, losses = train(config(tmp_path, base_quant=mode))
    assert losses[-1] < .5 * losses[0]
    adapter = wrapper.model.blocks[0].self_attn.q
    assert adapter.base.weight.dtype == torch.int8 and adapter.lora_up.weight.dtype == torch.float32
    base = load_file(str(tmp_path / "base.safetensors"))
    key = "blocks.0.self_attn.q.weight"
    for dtype in (torch.float32, torch.bfloat16):
        base[key] = base[key].to(dtype)
        merged = merge_lora_into_state_dict(base, tmp_path / "step-15/lora.safetensors")
        assert merged[key].dtype == dtype and not torch.equal(merged[key], base[key])


@CUDA
def test_offload_gradients(tiny, monkeypatch):
    cfg = TrainConfig()
    inject_lora(tiny.model)
    tiny.cuda().train()
    tiny.enable_gradient_checkpointing()
    batch, noise, t = fixed_batch(tiny, cfg, torch.device("cuda"))
    batch["prompt_embeds"] = batch["prompt_embeds"][:, :8, :32]
    refs = []
    original = torch.empty_like

    def track(*args, **kw):
        result = original(*args, **kw)
        if kw.get("pin_memory"):
            refs.append(weakref.ref(result))
        return result

    monkeypatch.setattr(torch, "empty_like", track)

    def gradients(enabled):
        tiny.zero_grad(set_to_none=True)
        with activation_offload(tiny, enabled, min_bytes=1):
            loss = packed_forward(tiny, batch, noise, t, cfg)[0].square().mean()
        loss.backward()
        return torch.cat([p.grad.flatten() for p in tiny.parameters() if p.requires_grad])

    baseline = gradients(False)
    actual = gradients(True)
    torch.testing.assert_close(actual, baseline)
    assert actual.isfinite().all() and actual.norm() > 0
    torch.cuda.synchronize()
    gc.collect()
    assert refs and all(r() is None for r in refs)


@CUDA
@pytest.mark.parametrize("layers,count,h2d", [(2, 1, True), (4, 2, True), (2, 2, False)])
def test_swap(tmp_path, layers, count, h2d):
    cfg = config(tmp_path, blocks_to_swap=count, steps=2, block_swap_h2d_only=h2d)
    cfg.synthetic["num_layers"] = layers
    cfg.gradient_checkpointing = h2d
    wrapper, _ = train(cfg)
    for i, block in enumerate(wrapper.model.blocks):
        base = block.self_attn.q.base.weight
        assert base.is_pinned() if i in swap_indices(layers, count, h2d) else base.is_cuda
        grads = [p.grad for p in block.parameters() if p.requires_grad]
        assert all(g.is_cuda and g.isfinite().all() for g in grads)
        assert sum(g.norm() for g in grads) > 0


@CUDA
@torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
def test_combined_resume(tmp_path, monkeypatch):
    import matrix_game.training.trainer as trainer
    monkeypatch.setattr(trainer, "activation_offload",
                        lambda *args, **kw: activation_offload(*args, min_bytes=1, **kw))
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", True)
    cfg = config(tmp_path, blocks_to_swap=2, activation_offload=True, base_quant="int8_convrot",
                 precision="fp16", steps=10, save_every=5)
    cfg.synthetic["num_layers"] = 4
    wrapper, losses = train(cfg)
    assert all(map(math.isfinite, losses)) and losses[-1] < losses[0]
    for i in (1, 3):
        layer = wrapper.model.blocks[i].self_attn.q
        assert layer.base.weight.is_pinned() and layer.base.scale_weight.is_pinned()
        assert layer.alpha.is_cuda and layer.lora_down.weight.is_cuda
        assert layer.lora_up.weight.grad.norm() > 0
    saved = tmp_path / "step-5"
    state = torch.load(saved / "optimizer.pt", map_location="cpu", weights_only=True)
    assert state["scaler"]["_growth_tracker"] == 5
    cfg.output = str(tmp_path / "resume")
    _, tail = train(cfg, saved)
    torch.testing.assert_close(torch.tensor(tail), torch.tensor(losses[5:]))
    final = torch.load(Path(cfg.output) / "step-10/optimizer.pt", map_location="cpu", weights_only=True)
    assert final["scaler"]["_growth_tracker"] == 10


@CUDA
def test_peak(tmp_path, monkeypatch):
    import matrix_game.training.trainer as trainer

    def full_resolution(wrapper, cfg, device):
        batch, noise, t = fixed_batch(wrapper, cfg, device)
        for key in ("target_latent", "control_latent", "sink_latent"):
            batch[key] = torch.randn(*batch[key].shape[:3], 30, 54, device=device)
        return batch, torch.randn_like(batch["target_latent"]), t

    monkeypatch.setattr(trainer, "fixed_batch", full_resolution)

    def peak(name, **kwargs):
        gc.collect()
        torch.cuda.empty_cache()
        cfg = config(tmp_path / name, precision="bf16", steps=1,
                     synthetic=dict(dim=1024, num_heads=8, ffn_dim=4096, num_layers=6), **kwargs)
        model, _ = train(cfg)
        return torch.cuda.max_memory_allocated() / 1e9

    baseline = peak("base")
    optimized = peak("optimized", base_quant="int8_convrot", activation_offload=True, blocks_to_swap=3)
    print(torch.cuda.get_device_name(), "peak_vram_gb", baseline, optimized)
    assert optimized < baseline

@CUDA
def test_cached_shapes(tmp_path):
    """Random checkpoint and data exercising the same input path as cached clips."""
    from safetensors.torch import save_file
    from matrix_game.training.tiny import write_base

    checkpoint = write_base(tmp_path, dim=128, num_heads=2, ffn_dim=512, num_layers=2)
    cache = tmp_path / "cache"
    cache.mkdir()
    target = torch.randn(2, 48, 30, 54)
    save_file(dict(target_latent=target, sink_latent=target[:1].clone(),
                   control_latent=torch.randn_like(target), prompt_embeds=torch.randn(512, 4096)),
              str(cache / "sample.safetensors"), metadata=dict(vae_backend="wan", source="synthetic"))
    cfg = TrainConfig.read(ROOT / "castle_restyle_colab_16g.yaml", checkpoint=checkpoint,
                           model_dir=tmp_path, cache=cache, output=tmp_path / "run", steps=2,
                           blocks_to_swap=1, quant_groupsize=128, precision="fp16")
    cfg.save_every = 1
    model, losses = train(cfg)
    assert all(map(math.isfinite, losses))
    _, tail = train(cfg, cfg.output / "step-1")
    assert len(tail) == 1 and math.isfinite(tail[0])
    assert all(b.self_attn.q.lora_up.weight.grad.norm() > 0 for b in model.model.blocks)

def test_cpu_cli(tmp_path):
    from matrix_game.training.cli import main
    main(["train-lora", "--config", str(ROOT / "tiny_synthetic.yaml"), "--output", str(tmp_path),
          "--steps", "2", "--save-every", "1", "--lr", ".002", "--lora-rank", "4",
          "--device", "cpu", "--precision", "auto", "--base-quant", "int8_convrot",
          "--blocks-to-swap", "1", "--activation-offload", "--activation-offload-dtype", "fp8_e4m3",
          "--optimizer", "adamw"])
    assert (tmp_path / "step-1/optimizer.pt").exists()
    state = load_file(str(tmp_path / "step-2/lora.safetensors"))
    assert state["blocks.0.self_attn.q.lora_down.weight"].shape == (4, 256)


def test_t5_low_memory(tmp_path, monkeypatch):
    from matrix_game.inference import wrappers
    from matrix_game.inference.wan.modules.t5 import umt5_xxl

    def small(**kwargs):
        return umt5_xxl(vocab_size=16, dim=16, dim_attn=16, dim_ffn=32, num_heads=2,
                        encoder_layers=1, **kwargs)

    monkeypatch.setattr(wrappers, "umt5_xxl", small)
    monkeypatch.setattr(wrappers, "HuggingfaceTokenizer", lambda **kw: None)
    model = small(encoder_only=True, return_tokenizer=False, device="cpu", dtype=torch.bfloat16)
    path = tmp_path / "text.pth"
    torch.save(model.state_dict(), path)
    loaded = wrappers.WanTextEncoder(path, low_memory=True)
    for k, v in loaded.text_encoder.state_dict().items():
        torch.testing.assert_close(v, model.state_dict()[k])


@CUDA
def test_optional_fp8():
    x = torch.linspace(-4, 4, 1024, device="cuda", requires_grad=True)
    with activation_offload(torch.nn.Identity(), True, "fp8_e4m3", min_bytes=1):
        loss = x.square().sum()
    loss.backward()
    if torch.cuda.get_device_capability() < (8, 9):
        torch.testing.assert_close(x.grad, 2*x)
    assert (x.grad - 2*x).norm() < .05 * (2*x).norm()

@pytest.mark.parametrize("context", [True, False])
def test_long_mask(context):
    from matrix_game.training.losses import packed_sdpa
    from matrix_game.inference.wan.modules.causal_model import CausalWanModel
    if context:
        mask = CausalWanModel._prepare_teacher_forcing_mask_ctx("cpu", 2, 257, 1, False, 1, torch.tensor([1]))
    else:
        mask = CausalWanModel._prepare_teacher_forcing_mask("cpu", 2, 257, 1, True)
    n = (4 + int(context)) * 257
    q, k, v = torch.randn(3, 1, n, 1, 8)
    idx = torch.arange(n)
    full = mask.mask_mod(0, 0, idx[:, None], idx[None, :])
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=full)
    torch.testing.assert_close(packed_sdpa(q, k, v, mask), expected.transpose(1, 2))
