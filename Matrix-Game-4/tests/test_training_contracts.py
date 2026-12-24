from types import SimpleNamespace

import pytest
import torch

from matrix_game.inference.wan.modules import causal_model
from matrix_game.inference.wrappers import init_kv_cache, init_crossattn_cache
from matrix_game.inference.rollout import set_attention_window
from matrix_game.training.config import profile
from matrix_game.training.lora import inject_lora
from matrix_game.training.losses import packed_forward, sample_steps, objective, loss_mask


@pytest.mark.parametrize("scene,mode", [("racing", "continuous_flow"), ("castle", "distilled_steps")])
def test_packed(tiny, scene, mode):
    args = profile("quality", scene)
    crop = scene == "racing"
    cfg = SimpleNamespace(sink_mode=args.sink_mode, tf_crop=crop, mode=mode, prediction="x0",
                          preset="quality", raw_steps=None, raw_first_steps=(1000,), aux_weight=0.)
    inject_lora(tiny.model)
    tiny.train()
    tiny.enable_gradient_checkpointing()
    assert tiny.model.training and tiny.model.gradient_checkpointing and tiny.is_causal
    x = torch.randn(1, 4, 48, 4, 4)
    batch = dict(target_latent=x, control_latent=torch.randn_like(x), sink_latent=x[:, :1].clone(),
                 prompt_embeds=torch.randn(1, 8, 32))
    noise = torch.randn_like(x)
    t = sample_steps(tiny.scheduler, cfg, x)
    assert t[0, 0] == (0 if crop else 1000)
    assert loss_mask(t, crop).tolist() == [[int(not crop), 1, 1, 1]]
    seen = []
    handle = tiny.model.register_forward_pre_hook(lambda m, a, kw: seen.append((a[0], kw)), with_kwargs=True)
    pred = packed_forward(tiny, batch, noise, t, cfg)
    handle.remove()
    packed, kw = seen[0]
    clean = kw["clean_x"]
    assert clean.shape == packed.shape == (1, 148, 4, 4, 4)
    assert torch.equal(clean[:, :48], x.transpose(1, 2)) and not clean[:, 48:].any()
    assert torch.equal(packed[:, 48:96], batch["control_latent"].transpose(1, 2))
    assert not packed[:, 96:].any()
    expected = tiny.scheduler.add_noise(x.flatten(0, 1), noise.flatten(0, 1), t).view_as(x)
    if crop:
        expected[:, 0] = x[:, 0]
        assert not pred[0][:, 0].any()
    else:
        assert not kw["ctx_x"][:, 48:].any() and kw["rope_offset"] == 1
    assert torch.equal(packed[:, :48], expected.transpose(1, 2))
    loss = objective(pred, x, noise, t, tiny.scheduler, cfg)
    loss.backward(retain_graph=crop)
    grads = {}
    for name, p in tiny.named_parameters():
        assert (p.grad is not None) == ("lora_" in name)
        if p.grad is not None:
            grads[name] = p.grad.clone()
    assert any(g.abs().sum() > 0 for g in grads.values())
    if crop:
        changed = x.clone()
        changed[:, 0] += 99
        tiny.zero_grad()
        other = objective(pred, changed, noise, t, tiny.scheduler, cfg)
        assert torch.equal(loss, other)
        other.backward()
        for name, g in grads.items():
            assert torch.equal(g, tiny.get_parameter(name).grad)
    # Perturb both streams at t+1 so an incorrect clean-history mask also fails.
    batch["target_latent"] = x.clone()
    batch["target_latent"][:, -1] += 10
    noise[:, -1] += 10
    after = packed_forward(tiny, batch, noise, t, cfg)[0]
    assert torch.equal(pred[0][:, :-1], after[:, :-1])
    assert not torch.equal(pred[0][:, -1], after[:, -1])


@pytest.mark.parametrize("scene,mode", [("castle", "fixed"), ("racing", "future")])
@torch.no_grad()
def test_kv_overflow(tiny, scene, mode, monkeypatch):
    assert profile("quality", scene).sink_rope_mode == mode
    set_attention_window(tiny, 21, 1)
    kv = init_kv_cache(tiny, 1, 21, torch.float32, "cpu")
    xc = init_crossattn_cache(tiny, 1, torch.float32, "cpu")
    for layer in kv:
        layer["k_sink_raw"] = torch.zeros_like(layer["k"][:, :1])
    keys = []
    attention = causal_model.attention

    def observe(q, k, v):
        keys.append(k[:, :1].clone())
        return attention(q, k, v)

    monkeypatch.setattr(causal_model, "attention", observe)
    frames = torch.randn(1, 24, 48, 2, 2)
    cond = dict(prompt_embeds=torch.randn(1, 8, 32), control_latent=torch.randn_like(frames))
    for i in range(24):
        keys.clear()
        kwargs = dict(current_start=i, kv_cache=kv, crossattn_cache=xc,
                      drop_control=i == 0, sink_rope_mode=mode)
        t = torch.tensor([[1000. if i else 0.]])
        result = tiny(frames[:, i:i+1], cond, t, **kwargs)[0]
        if i == 22:
            changed = cond["control_latent"].clone()
            changed[:, i+1] += 100
            replay = tiny(frames[:, i:i+1], dict(cond, control_latent=changed), t, **kwargs)[0]
            assert torch.equal(result, replay)
        if i == 0:
            anchor = keys[0]
        if i >= 21:
            assert kv[0]["local_end_index"].item() == 21
            assert torch.equal(anchor, kv[0]["k"][:, :1])
            pos = 0 if i == 21 else (i - 21 if mode == "fixed" else i + 11)
            expected = causal_model.causal_rope_apply(kv[0]["k_sink_raw"], torch.tensor([[1, 1, 1]]),
                                                      tiny.model.freqs, pos)
            torch.testing.assert_close(keys[0], expected)


def test_first_frame_requires_tf_crop():
    from matrix_game.training.config import TrainConfig
    with pytest.raises(ValueError, match="first_frame"):
        TrainConfig(scene="racing", tf_crop=False)


def test_single_window_clip_limit(tiny, tmp_path):
    from safetensors.torch import save_file
    from matrix_game.training.dataset import PairDataset

    for sink_mode, bad_len in (("kv_only", 21), ("first_frame", 22)):
        cfg = SimpleNamespace(sink_mode=sink_mode, tf_crop=sink_mode == "first_frame")
        x = torch.zeros(1, bad_len, 48, 2, 2)
        batch = dict(target_latent=x, control_latent=x, sink_latent=x[:, :1],
                     prompt_embeds=torch.zeros(1, 8, 32))
        with pytest.raises(ValueError, match="single-window limit"):
            packed_forward(tiny, batch, x, torch.zeros(1, bad_len), cfg)

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    save_file(
        dict(
            target_latent=torch.zeros(21, 48, 30, 54, dtype=torch.bfloat16),
            control_latent=torch.zeros(21, 48, 30, 54, dtype=torch.bfloat16),
            sink_latent=torch.zeros(1, 48, 30, 54, dtype=torch.bfloat16),
            prompt_embeds=torch.zeros(512, 4096, dtype=torch.bfloat16),
        ),
        str(cache_dir / "000000.safetensors"),
        metadata={"vae_backend": "wan"},
    )
    assert len(PairDataset(cache_dir, "wan", max_latents=21)) == 1
    with pytest.raises(ValueError, match="single-window limit"):
        PairDataset(cache_dir, "wan", max_latents=20)


def test_quant_loader_rejects_missing_bias_and_bad_shape(tmp_path):
    from safetensors.torch import load_file, save_file
    from matrix_game.inference.loading import build_dit
    from matrix_game.training.quant import load_quantized_dit
    from matrix_game.training.tiny import write_base

    base = write_base(tmp_path, dim=64, ffn_dim=128, num_heads=2, num_layers=2,
                      text_len=8, text_dim=32)
    sd = load_file(str(base))

    no_bias = {k: v for k, v in sd.items() if k != "blocks.0.self_attn.q.bias"}
    p_no_bias = tmp_path / "no_bias.safetensors"
    save_file(no_bias, str(p_no_bias))
    wrapper = build_dit(str(tmp_path), None, is_causal=True, timestep_shift=5.0,
                        dtype=torch.float32, load_weights=False)
    with pytest.raises(RuntimeError, match="Bias missing"):
        load_quantized_dit(wrapper, p_no_bias, torch.float32, "int8", 0)

    bad_shape = dict(sd)
    bad_shape["blocks.0.self_attn.q.weight"] = sd["blocks.0.self_attn.q.weight"][:-1].clone()
    p_bad_shape = tmp_path / "bad_shape.safetensors"
    save_file(bad_shape, str(p_bad_shape))
    wrapper2 = build_dit(str(tmp_path), None, is_causal=True, timestep_shift=5.0,
                         dtype=torch.float32, load_weights=False)
    with pytest.raises(RuntimeError, match="Shape mismatch"):
        load_quantized_dit(wrapper2, p_bad_shape, torch.float32, "int8", 0)
