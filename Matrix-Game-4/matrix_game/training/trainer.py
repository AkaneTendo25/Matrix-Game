import json
import math
import shutil
from pathlib import Path
import time
import warnings

import torch

from matrix_game.inference.loading import build_dit
from matrix_game.inference.loader import resolve_dtype
from .quant import load_quantized_dit, quantize_blocks
from .offload import BlockSwap, activation_offload
from .dataset import PairDataset
from .lora import inject_lora, save_lora, load_lora
from .losses import sample_steps, packed_forward, packed_sdpa, objective
from .tiny import write_base


def fixed_batch(wrapper, cfg, device):
    torch.manual_seed(cfg.seed)
    # A repeating texture with local variation and a channel-wise restyle.
    def texture():
        tile = torch.randn(1, 1, 48, 2, 2, device=device)
        return tile.repeat(1, 4, 1, 2, 2) + .15 * torch.randn(1, 4, 48, 4, 4, device=device)

    control = 1.5 * texture()
    target = control.roll(3, dims=2)
    batch = dict(target_latent=target, sink_latent=target[:, :1],
                 control_latent=control,
                 prompt_embeds=torch.randn(1, 512, 4096, device=device))
    return batch, torch.randn_like(target), sample_steps(wrapper.scheduler, cfg, target)


def make_optimizer(cfg, params, device):
    if cfg.optimizer == "adamw8bit":
        if device.type == "cuda":
            try:
                from bitsandbytes.optim import AdamW8bit
                return AdamW8bit(params, lr=cfg.lr)
            except (ImportError, OSError, RuntimeError) as exc:
                warnings.warn(str(exc))
        warnings.warn("AdamW8bit unavailable, using torch AdamW")
    return torch.optim.AdamW(params, lr=cfg.lr)


def train(cfg, resume=None):
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if cfg.device == "auto" else cfg.device)
    cuda = device.type == "cuda"
    if cuda and cfg.precision == "fp32":
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    dtype = resolve_dtype(device, cfg.precision)
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(cfg.seed)
    out = Path(cfg.output)
    out.mkdir(parents=True, exist_ok=True)
    if cfg.synthetic:
        root = out
        if resume:
            source = Path(resume).parent
            if source.resolve() != out.resolve():
                for name in ("config.json", "base.safetensors"):
                    shutil.copyfile(source / name, out / name)
            checkpoint = str(root / "base.safetensors")
        else:
            checkpoint = write_base(out, **cfg.synthetic)
    else:
        root = cfg.model_dir or Path(cfg.resources) / "base"
        checkpoint = cfg.checkpoint or Path(cfg.resources) / "models" / cfg.scene / "model.safetensors"
        max_latents = 20 if cfg.sink_mode == "kv_only" else 21
        dataset = PairDataset(cfg.cache, cfg.vae_backend, cfg.control_backend,
                              allow_mock=False, max_latents=max_latents)
    if str(checkpoint).endswith(".safetensors") and cfg.base_quant != "none":
        wrapper = build_dit(str(root), None, is_causal=True, timestep_shift=5.0, dtype=dtype, load_weights=False)
        load_quantized_dit(wrapper, checkpoint, dtype, cfg.base_quant, cfg.quant_groupsize)
        for block in wrapper.model.blocks:
            block.self_attn.packed_sdpa = packed_sdpa
        inject_lora(wrapper.model, cfg.lora_rank, cfg.lora_alpha, cfg.train_patch_emb, device=device)
    else:
        wrapper = build_dit(str(root), str(checkpoint), is_causal=True, timestep_shift=5.0, dtype=dtype)
        for block in wrapper.model.blocks:
            block.self_attn.packed_sdpa = packed_sdpa
        inject_lora(wrapper.model, cfg.lora_rank, cfg.lora_alpha, cfg.train_patch_emb, device=device)
        quantize_blocks(wrapper.model, cfg.base_quant, cfg.quant_groupsize)
    swap = BlockSwap(wrapper, device, cfg.blocks_to_swap, cfg.block_swap_h2d_only)
    swapped = swap.active if swap.host and not cfg.gradient_checkpointing else None
    wrapper.train()
    if cfg.gradient_checkpointing:
        wrapper.enable_gradient_checkpointing()
    scaler = torch.amp.GradScaler("cuda", enabled=cuda and dtype == torch.float16, init_scale=1024.)
    params = [p for p in wrapper.parameters() if p.requires_grad]
    optimizer = make_optimizer(cfg, params, device)
    fixed = fixed_batch(wrapper, cfg, device) if cfg.synthetic else None
    start = 0
    if resume:
        state = torch.load(Path(resume) / "optimizer.pt", map_location="cpu", weights_only=True)
        load_lora(wrapper.model, Path(resume) / "lora.safetensors")
        optimizer.load_state_dict(state["optimizer"])
        if state.get("scaler") and scaler.is_enabled():
            scaler.load_state_dict(state["scaler"])
        start = state["step"]
        torch.set_rng_state(state["rng"])
        if cuda and state["cuda"] is not None:
            torch.cuda.set_rng_state(state["cuda"], device)
        del state
    history = []
    i = start
    while i < cfg.steps:
        tick = time.perf_counter()
        progress = (i - cfg.warmup) / (cfg.steps - cfg.warmup)
        factor = (i+1)/cfg.warmup if i < cfg.warmup else .5 * (1 + math.cos(math.pi * progress))
        optimizer.param_groups[0]["lr"] = cfg.lr * factor
        optimizer.zero_grad(set_to_none=True)
        total = 0.
        for _ in range(cfg.gradient_accumulation):
            if fixed:
                batch, noise, t = fixed
            else:
                item = dataset[torch.randint(len(dataset), ()).item()]
                batch = {k: v[None].to(device, dtype) for k, v in item.items()}
                noise = torch.randn_like(batch["target_latent"])
                t = sample_steps(wrapper.scheduler, cfg, noise)
            offload = activation_offload(wrapper, cfg.activation_offload, cfg.activation_offload_dtype,
                                         swapped=swapped)
            with offload, torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
                pred = packed_forward(wrapper, batch, noise, t, cfg)
            loss = objective(pred, batch["target_latent"], noise, t, wrapper.scheduler, cfg)
            loss = loss / cfg.gradient_accumulation
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            scaler.scale(loss).backward()
            total += loss.item()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=not scaler.is_enabled())
        scaler.step(optimizer)
        scaler.update()
        if not torch.isfinite(norm):
            if scaler.get_scale() < 1e-6:
                raise FloatingPointError("Persistent gradient overflow")
            continue
        if cuda:
            torch.cuda.synchronize(device)
        i += 1
        step = i
        history.append(total)
        print(json.dumps(dict(step=step, loss=total, grad_norm=norm.item(),
                              step_ms=1000*(time.perf_counter()-tick),
                              peak_vram_gb=torch.cuda.max_memory_allocated(device)/1e9 if cuda else 0)), flush=True)
        evaluate = cfg.eval_every and step % cfg.eval_every == 0
        if step % cfg.save_every == 0 or step == cfg.steps or evaluate:
            folder = out / f"step-{step}"
            folder.mkdir(exist_ok=True)
            save_lora(wrapper.model, folder / "lora.safetensors", cfg.scene, cfg.vae_backend)
            torch.save(dict(step=step, scaler=scaler.state_dict(), optimizer=optimizer.state_dict(), rng=torch.get_rng_state(),
                            cuda=torch.cuda.get_rng_state(device) if cuda else None), folder / "optimizer.pt")
            if evaluate:
                from .preview import preview
                wrapper.cpu()
                if cuda:
                    torch.cuda.empty_cache()
                try:
                    preview(cfg, folder, root, checkpoint)
                finally:
                    swap.place(wrapper)
    return wrapper, history
