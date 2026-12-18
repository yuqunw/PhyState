"""Flow-matching samplers for the dynamics model (Euler steps on the predicted velocity eps - z).

Two regimes, as in the paper:
  * rollout_autoregressive (camera-controlled Kubric model): each new frame is denoised from pure noise given a
    sliding window of the most recent clean frames (observed or generated), then appended to the window.
  * generate_jointly (robot model): all future frames are denoised together given the clean first frame and the
    gripper hint maps of the whole clip.
Latents here are standardized: (z - mean) / std with the statistics stored in the dynamics checkpoint.
"""
import torch


def time_grid(steps, shift, device):
    """Noise levels 1 -> 0 (steps + 1 values), with the resolution-dependent shift (1.0 = uniform)."""
    tg = torch.linspace(1, 0, steps + 1, device=device)
    return shift * tg / (1 + (shift - 1) * tg)


@torch.no_grad()
def sample_next(model, ctx, pose_win=None, steps=50, shift=1.0, generator=None, t_eps=0.05, prediction="velocity"):
    """ctx (K,C,h,w) clean context latents, pose_win (K+1,9) camera motion of the context frames and the new frame
    -> the new frame's latent (C,h,w). Runs in the dtype of the inputs (the paper's Kubric runs are fp32)."""
    dev = ctx.device
    K, C, h, w = ctx.shape
    ctx = ctx[None]
    kw = {}
    if model.use_clean_past:
        kw["clean_frames"] = torch.cat([ctx, ctx[:, -1:]], dim=1)            # the last slot is never read
    if pose_win is not None:
        kw["pose"] = pose_win[None].to(dev)
    tg = time_grid(steps, shift, dev)
    tau_ctx = torch.zeros(1, K, device=dev)
    x = torch.randn(1, C, h, w, device=dev, generator=generator)
    for i in range(steps):
        tau = torch.cat([tau_ctx, torch.full((1, 1), tg[i].item(), device=dev)], dim=1)
        pred = model(torch.cat([ctx, x[:, None]], dim=1), tau, **kw)[:, K]
        v = pred if prediction == "velocity" else (x - pred) / tg[i].clamp_min(t_eps)
        x = x - (tg[i] - tg[i + 1]) * v
    return x[0]


@torch.no_grad()
def rollout_autoregressive(model, ctx, num_frames, poses=None, window=6, steps=50, shift=1.0, seed=0):
    """ctx (K,C,h,w) standardized latents of the observed frames -> predicted latents of frames K..num_frames-1,
    (num_frames-K, C, h, w). The context window starts with the K observed frames and grows with each generated
    frame up to `window` frames, then slides. poses (num_frames, 9) = camera motion into every frame
    (phystate.camera.rel9), or None for a static camera. Frame j is sampled with noise seed `seed + j`."""
    dev = ctx.device
    buf = list(ctx)
    gen = torch.Generator(device=dev)
    if poses is None and model.pose_conditioning:
        poses = torch.zeros(num_frames, 9, device=dev)
    preds = []
    for j in range(len(buf), num_frames):
        k = min(len(buf), window)
        gen.manual_seed(seed + j)
        p = sample_next(model, torch.stack(buf[-k:]), poses[j - k:j + 1] if poses is not None else None,
                        steps, shift, gen)
        preds.append(p)
        buf.append(p)
    return torch.stack(preds)


@torch.no_grad()
def generate_jointly(model, first, num_frames, robot_hint, steps=10, shift=1.0, noise=None, generator=None,
                     dtype=torch.bfloat16):
    """first (B,C,h,w) standardized latent of the observed frame -> (B,num_frames,C,h,w): frame 0 is `first`
    (clean, tau = 0) and frames 1.. are denoised together under the gripper hint of all frames.
    noise (B,num_frames-1,C,h,w) or drawn from `generator`."""
    dev = first.device
    B, C, h, w = first.shape
    if noise is None:
        # drawn in (frame, row, column, channel) order, as in the paper's evaluation (its latents were stored
        # channels-last), so that a seed gives the paper's samples
        noise = torch.randn((B, num_frames - 1, h, w, C), device=dev, generator=generator)
        noise = noise.permute(0, 1, 4, 2, 3).contiguous()
    tg = time_grid(steps, shift, dev)
    x = noise.clone()
    pose = torch.zeros(B, num_frames, 9, device=dev)                         # static camera
    for k in range(steps):
        tau = torch.cat([torch.zeros(B, 1, device=dev), tg[k].expand(B, num_frames - 1)], dim=1)
        with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
            v = model(torch.cat([first[:, None], x], dim=1), tau, pose=pose, robot_hint=robot_hint)
        x = x - (tg[k] - tg[k + 1]) * v[:, 1:].float()
    return torch.cat([first[:, None], x], dim=1)
