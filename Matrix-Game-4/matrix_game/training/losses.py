import torch
from torch.nn import functional as F

from .config import resolve_training_schedule


def sample_steps(scheduler, cfg, target):
    b, frames = target.shape[:2]
    if cfg.mode == "continuous_flow":
        grid = first = scheduler.timesteps
    else:
        grid, first = resolve_training_schedule(cfg.preset, cfg.raw_steps, cfg.raw_first_steps,
                                                scheduler=scheduler)

    def draw(values, count):
        return values.to(target.device)[torch.randint(len(values), (b, count), device=target.device)]

    t = torch.cat([draw(first, 1), draw(grid, frames - 1)], dim=1)
    if cfg.tf_crop:
        if frames < 2:
            raise ValueError("tf_crop requires at least two latents")
        t[:, 0] = 0
    return t


def loss_mask(t, tf_crop):
    mask = torch.ones_like(t, dtype=torch.float32)
    if tf_crop:
        mask[:, 0] = 0
    return mask


def objective(pred, target, noise, t, scheduler, cfg):
    flow, x0 = pred
    mask = loss_mask(t, cfg.tf_crop)
    continuous = cfg.mode == "continuous_flow"
    if continuous or cfg.prediction == "velocity":
        error = flow.float() - (noise.float() - target.float())
    else:
        error = x0.float() - target.float()
    mse = error.square().flatten(2).mean(-1)
    # Scheduler weights vanish at 1000, so distilled grids need separate weights.
    weight = scheduler.training_weight(t).view_as(t) if continuous else (1000 / t.clamp_min(1)).square()
    loss = mse * weight
    if cfg.aux_weight:
        fn = F.l1_loss if cfg.aux_loss == "l1" else F.huber_loss
        loss = loss + cfg.aux_weight * fn(x0.float(), target.float(), reduction="none").flatten(2).mean(-1)
    return (loss * mask).sum() / mask.sum()


def packed_sdpa(q, k, v, block_mask):
    """Bound temporary mask size on long clips without compiled FlexAttention."""
    batch = torch.arange(len(q), device=q.device)[:, None, None, None]
    idx = torch.arange(q.shape[1], device=q.device)
    k, v = k.transpose(1, 2), v.transpose(1, 2)
    chunks = []
    for rows, query in zip(idx.split(512), q.split(512, dim=1)):
        mask = block_mask.mask_mod(batch, 0, rows[:, None], idx[None, :])
        chunks.append(F.scaled_dot_product_attention(query.transpose(1, 2), k, v, attn_mask=mask))
    return torch.cat(chunks, 2).transpose(1, 2)


def packed_forward(wrapper, batch, noise, t, cfg):
    clean = batch["target_latent"]
    max_latents = 20 if cfg.sink_mode == "kv_only" else 21
    if clean.shape[1] > max_latents:
        raise ValueError(
            f"Clip has {clean.shape[1]} latents, exceeding the {max_latents}-latent "
            f"single-window limit for sink_mode={cfg.sink_mode!r}"
        )
    ctx = None
    if cfg.sink_mode == "kv_only":
        # Separate clean context token. Frame zero of the clip remains a target.
        ctx = dict(latent=batch["sink_latent"], pos=[0], rope_offset=1)
    else:
        clean = torch.cat([batch["sink_latent"], clean[:, 1:]], dim=1)
    noisy = wrapper.scheduler.add_noise(clean.flatten(0, 1), noise.flatten(0, 1), t).view_as(clean)
    if cfg.tf_crop:
        noisy[:, 0] = clean[:, 0]
    cond = dict(prompt_embeds=batch["prompt_embeds"], control_latent=batch["control_latent"])
    return wrapper(noisy, cond, t, clean_x=clean, tf_crop=cfg.tf_crop, ctx=ctx)
