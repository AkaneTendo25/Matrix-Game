from pathlib import Path
import math
import torch

from matrix_game.training.config import TrainConfig
from matrix_game.training.cli import main
from safetensors.torch import load_file, save_file
from matrix_game.training.trainer import train, fixed_batch
from matrix_game.training.losses import packed_forward
from matrix_game.inference.loader import apply_lora
from matrix_game.inference.loading import build_dit

CONFIG = Path(__file__).parents[1] / "configs/training/tiny_synthetic.yaml"


def test_overfit(tmp_path):
    cfg = TrainConfig.read(CONFIG, output=str(tmp_path))
    model, losses = train(cfg)
    assert len(losses) == 15 and all(map(math.isfinite, losses))
    drop = (losses[0] - losses[14]) / losses[0]
    print("loss_0", losses[0], "loss_14", losses[14], "drop", drop)
    assert drop > .70
    cfg.output = str(tmp_path / "resumed")
    resumed, tail = train(cfg, tmp_path / "step-8")
    torch.testing.assert_close(torch.tensor(tail), torch.tensor(losses[8:]), atol=1e-6, rtol=1e-6)
    device = next(model.parameters()).device
    fresh = build_dit(str(tmp_path), str(tmp_path / "base.safetensors"), is_causal=True, timestep_shift=5.)
    apply_lora(fresh.model, Path(cfg.output) / "step-15/lora.safetensors")
    fresh.to(device)
    with torch.no_grad():
        batch = fixed_batch(model, cfg, device)
        live = packed_forward(resumed, *batch, cfg)[0]
        merged = packed_forward(fresh, *batch, cfg)[0]
        err = (live-merged).abs().max().item()
        print("reload max_abs_err", err)
        assert err < 1e-5
    path = tmp_path / "merged.safetensors"
    main(["export-merged", "--checkpoint", str(tmp_path / "base.safetensors"),
          "--lora_path", str(Path(cfg.output) / "step-15/lora.safetensors"), "--output", str(path)])
    for k, v in load_file(str(path)).items():
        assert torch.equal(fresh.model.state_dict()[k].cpu(), v)
    prefixed_in = tmp_path / "base_prefixed.safetensors"
    save_file({"model." + k: v for k, v in load_file(str(tmp_path / "base.safetensors")).items()}, str(prefixed_in))
    prefixed_out = tmp_path / "merged_prefixed.safetensors"
    main(["export-merged", "--checkpoint", str(prefixed_in),
          "--lora_path", str(Path(cfg.output) / "step-15/lora.safetensors"), "--output", str(prefixed_out)])
    prefixed_sd = load_file(str(prefixed_out))
    assert prefixed_sd and all(k.startswith("model.") for k in prefixed_sd)
    for k, v in prefixed_sd.items():
        assert torch.equal(fresh.model.state_dict()[k.removeprefix("model.")].cpu(), v)


def test_bf16_cli(tmp_path):
    config = tmp_path / "tiny.yaml"
    config.write_text(CONFIG.read_text().replace("fp32", "bf16").replace("steps: 15", "steps: 2")
                      + "gradient_accumulation: 2\nwarmup: 1\n")
    main(["train-lora", "--config", str(config), "--output", str(tmp_path)])
    assert (tmp_path / "step-2/lora.safetensors").is_file()
