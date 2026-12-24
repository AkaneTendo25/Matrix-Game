import pytest
import torch
from safetensors import safe_open
from matrix_game.inference.rollout import CausalV2VRollout, warp_steps
from matrix_game.inference.wrappers import init_kv_cache, init_crossattn_cache
from matrix_game.training.config import profile, resolve_training_schedule
from matrix_game.training.lora import inject_lora, save_lora, load_lora, merge_lora_into_state_dict


@pytest.mark.parametrize("preset,raw", [("quality", (1000, 500)), ("realtime", (1000,))])
def test_steps(tiny, preset, raw):
    s = tiny.scheduler
    args = profile(preset)
    assert args.steps == args.first_steps == raw and s.shift == 5
    rollout = CausalV2VRollout(tiny, s, warp_steps(s, args.steps), warp_steps(s, args.first_steps))
    steps, first = resolve_training_schedule(preset, scheduler=s)
    assert torch.equal(steps, rollout.steps) and torch.equal(first, rollout.steps_first)
    _, first = resolve_training_schedule(preset, raw, (1000, 750, 0), scheduler=s)
    assert torch.equal(first, s.timesteps[[0, 250]])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_merge(tiny, dtype, tmp_path):
    model = tiny.model.to(dtype)
    x = torch.randn(1, 1, 48, 4, 4, dtype=dtype)
    cond = dict(prompt_embeds=torch.randn(1, 8, 32, dtype=dtype), control_latent=x)

    def run():
        return tiny(x, cond, torch.ones(1, 1)*1000, current_start=0,
                    kv_cache=init_kv_cache(tiny, 1, 4, dtype, "cpu"),
                    crossattn_cache=init_crossattn_cache(tiny, 1, dtype, "cpu"))[0].float()

    base = run()
    weights = {k: v.clone() for k, v in model.state_dict().items()}
    inject_lora(model, train_patch_emb=True)
    assert torch.equal(base, run())
    ups = [v for k, v in model.named_parameters() if "lora_up" in k]
    assert len(ups) == 21
    for v in ups:
        v.normal_(std=.01)
    live = run()
    assert not torch.equal(live, base)
    path = tmp_path / "adapter.safetensors"
    save_lora(model, path, "castle", "wan")
    with safe_open(str(path), framework="pt") as f:
        assert f.metadata() == dict(format="matrix_game_lora_v1", scene="castle",
                                    rank="8", alpha="8.0", vae_backend="wan")
    for v in ups:
        v.zero_()
    load_lora(model, path)
    assert torch.equal(run(), live)
    from matrix_game.training.lora import Adapter
    for name, layer in list(model.named_modules()):
        if isinstance(layer, Adapter):
            model.set_submodule(name, layer.base)
    model.load_state_dict(merge_lora_into_state_dict(weights, path))
    merged = run()
    if dtype == torch.float32:
        assert (live - merged).abs().max() < 1e-5
    else:
        assert torch.cosine_similarity(live.flatten(), merged.flatten(), dim=0) > .9995
        torch.testing.assert_close(live, merged, rtol=.01, atol=.02)
    model.load_state_dict(weights)
    assert torch.equal(base, run())
