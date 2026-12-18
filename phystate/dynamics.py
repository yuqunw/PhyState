"""PhyState dynamics model: a factorized space-time diffusion transformer over latent sequences.

Each block runs spatial self-attention within a frame (axial 2D RoPE), temporal self-attention across frames at
each location (1D RoPE; causal for the camera-controlled Kubric model, bidirectional for the robot model) and an
AdaLN-modulated SwiGLU MLP. The conditioning vector of every frame is the embedding of its noise level tau plus,
when used, the embedding of the camera motion into that frame (`pose`, see phystate.camera.rel9). Register
frames are prepended on the time axis. The Kubric model also adds a projection of the previous clean latent to
each frame's tokens. The robot model adds the gripper hint maps through a ControlNet (phystate.robot_hint).

The architecture follows MIRA (https://github.com/mira-wm/mira, Apache-2.0). The flow-matching convention:
z_tau = (1 - tau) z + tau * eps, and the network predicts the velocity eps - z (see phystate.sampling).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .robot_hint import RobotHintControlNet


_ID6 = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)


def view_rel9(E):
    """E (B,V,4,4) world->camera (OpenCV) -> (B,V,9) pose of every camera relative to view 0, in the rel9 layout of
    phystate.camera ([R_0^T (c_v - c_0); 6D(R_0^T R_v) - 6D(I)], R = camera->world rotation, c = camera centre), unscaled.
    View 0 -> 0."""
    R = E[..., :3, :3].transpose(-1, -2)
    c = -(R @ E[..., :3, 3:])[..., 0]
    R0t = R[:, :1].transpose(-1, -2)
    R_rel = R0t @ R
    t_rel = (R0t @ (c - c[:, :1])[..., None])[..., 0]
    r6 = torch.cat([R_rel[..., :, 0], R_rel[..., :, 1]], -1) - R_rel.new_tensor(_ID6)
    return torch.cat([t_rel, r6], -1)


def _timestep_embedding(t_flat, dim, max_period=10_000):
    half = dim // 2
    exponent = -math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t_flat.device) / half
    emb = t_flat.float()[:, None] * torch.exp(exponent)[None, :]
    return torch.cat([emb.sin(), emb.cos()], dim=-1)


class DiffusionTimeEmbedding(nn.Module):
    def __init__(self, dim, n_freq=128):
        super().__init__()
        self.n_freq = n_freq
        self.mlp = nn.Sequential(nn.Linear(2 * n_freq, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t_flat):                       # (N,) in [0,1] -> (N, dim)
        return self.mlp(_timestep_embedding(1000 * t_flat, 2 * self.n_freq).to(self.mlp[0].weight.dtype))


class TemporalRoPE(nn.Module):
    """Time-axis RoPE; frame index / fps gives the position in seconds."""

    def __init__(self, dim, fps=10.0, max_period_sec=64.0):
        super().__init__()
        ds = torch.arange(dim // 2, dtype=torch.float32)
        self.register_buffer("w", torch.exp(ds * (-math.log(max_period_sec) * 2 / dim)), persistent=False)
        self.fps = fps

    def forward(self, n, device):
        freqs = (torch.arange(n, dtype=torch.float32, device=device) / self.fps)[:, None] * self.w.to(device)[None, :]
        return freqs.cos().repeat_interleave(2, -1), freqs.sin().repeat_interleave(2, -1)


class SpatialRoPE2D(nn.Module):
    """Axial 2D RoPE over the (h, w) latent grid."""

    def __init__(self, dim, max_period=100.0):
        super().__init__()
        n = (dim // 2) // 2
        lo, hi = 2 * math.pi / max_period, math.pi
        k = torch.arange(n, dtype=torch.float32)
        self.register_buffer("inv_freq", lo * (hi / lo) ** (k / max(n - 1, 1)), persistent=False)
        self.dim = dim

    def _axis(self, size, device):
        f = torch.arange(size, dtype=torch.float32, device=device)[:, None] * self.inv_freq.to(device)[None, :]
        return f.cos().repeat_interleave(2, -1), f.sin().repeat_interleave(2, -1)

    def forward(self, h, w, device):
        cy, sy = self._axis(h, device)
        cx, sx = self._axis(w, device)
        cos = torch.cat([cy[:, None].expand(h, w, -1), cx[None].expand(h, w, -1)], -1).reshape(h * w, self.dim)
        sin = torch.cat([sy[:, None].expand(h, w, -1), sx[None].expand(h, w, -1)], -1).reshape(h * w, self.dim)
        return cos, sin


def _apply_rope(x, freqs):
    """x (B, T, nh, hd); freqs (T, hd) with repeat-interleaved pairs."""
    cos, sin = freqs
    x = x.permute(0, 2, 1, 3)
    xr, xi = x.unflatten(-1, (-1, 2)).unbind(-1)
    x_rot = torch.stack([-xi, xr], dim=-1).flatten(-2)
    out = (x.float() * cos + x_rot.float() * sin).to(x.dtype)
    return out.permute(0, 2, 1, 3)


class QKLayerNorm(nn.Module):
    def __init__(self, shape, eps=1e-5):
        super().__init__()
        self.qk_scale = nn.Parameter(torch.ones(shape))
        self.eps = eps

    def forward(self, x):
        d = x.dtype
        x = x.float()
        x = (x - x.mean(-1, keepdim=True)) * torch.rsqrt(x.var(-1, unbiased=False, keepdim=True) + self.eps)
        return (self.qk_scale.float() * x).to(d)


class SelfAttention(nn.Module):
    def __init__(self, dim, num_heads, causal):
        super().__init__()
        self.nh, self.hd, self.causal = num_heads, dim // num_heads, causal
        self.wqkv = nn.Linear(dim, 3 * dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.q_ln = QKLayerNorm((num_heads, self.hd))
        self.k_ln = QKLayerNorm((num_heads, self.hd))

    def forward(self, x, rope):
        b, t, _ = x.shape
        q, k, v = self.wqkv(x).chunk(3, dim=-1)
        q = _apply_rope(self.q_ln(q.view(b, t, self.nh, self.hd)), rope)
        k = _apply_rope(self.k_ln(k.view(b, t, self.nh, self.hd)), rope)
        v = v.view(b, t, self.nh, self.hd)
        q, k, v = (a.transpose(1, 2) for a in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        return self.wo(y.transpose(1, 2).reshape(b, t, self.nh * self.hd))


class AdaptiveLayerNorm(nn.Module):
    def __init__(self, dim, cond_dim):
        super().__init__()
        self.ln = nn.LayerNorm(dim, elementwise_affine=False)
        self.gamma_beta = nn.Linear(cond_dim, 2 * dim)

    def forward(self, x, cond):
        g, b = self.gamma_beta(cond).chunk(2, dim=-1)
        return (1 + g) * self.ln(x) + b


class FeedForward(nn.Module):
    """SwiGLU; hidden width = 2/3 * 4 * dim rounded up to a multiple of 256."""

    def __init__(self, dim, mult=4, multiple_of=256):
        super().__init__()
        h = int(2 * mult * dim / 3)
        h = multiple_of * ((h + multiple_of - 1) // multiple_of)
        self.swish_linear = nn.Linear(dim, h, bias=False)
        self.gate_linear = nn.Linear(dim, h, bias=False)
        self.output_linear = nn.Linear(h, dim, bias=False)

    def forward(self, x):
        return self.output_linear(F.silu(self.swish_linear(x)) * self.gate_linear(x))


class AdaSTBlock(nn.Module):
    """Spatial attention (within a frame) + temporal attention (across frames) + AdaLN SwiGLU, on (B, T, S, C)."""

    def __init__(self, dim, num_heads, causal):
        super().__init__()
        self.space_attn_ln = nn.LayerNorm(dim)
        self.space_attn = SelfAttention(dim, num_heads, causal=False)
        self.time_attn_ln = nn.LayerNorm(dim)
        self.time_attn = SelfAttention(dim, num_heads, causal=causal)
        self.mlp_ln = AdaptiveLayerNorm(dim, dim)
        self.mlp = FeedForward(dim)

    def forward(self, x, cond, t_rope, s_rope):
        b, t, s, c = x.shape
        xs = x.reshape(b * t, s, c)
        x = (xs + self.space_attn(self.space_attn_ln(xs), s_rope)).reshape(b, t, s, c)
        xt = x.transpose(1, 2).reshape(b * s, t, c)
        x = (xt + self.time_attn(self.time_attn_ln(xt), t_rope)).reshape(b, s, t, c).transpose(1, 2)
        return x + self.mlp(self.mlp_ln(x, cond))


class FactorizedDiT(nn.Module):
    def __init__(self, input_size=16, in_channels=32, hidden_size=1152, depth=13, num_heads=16, temporal_fps=10.0,
                 causal=True, n_registers=8, use_clean_past=True, pose_conditioning=True, controlnet=None):
        """controlnet: None, or dict(layers=6, canvas=512) for the robot model (gripper hint maps)."""
        super().__init__()
        assert controlnet is None or not use_clean_past, "the robot model has no clean-past input"
        assert not use_clean_past or causal, "the clean-past input needs causal temporal attention"
        self.in_channels, self.hidden_size = in_channels, hidden_size
        self.n_registers, self.use_clean_past, self.pose_conditioning = n_registers, use_clean_past, pose_conditioning
        head_dim = hidden_size // num_heads
        self.latent_tokens_proj = nn.Linear(in_channels, hidden_size)
        self.past_proj = nn.Linear(in_channels, hidden_size) if use_clean_past else None
        self.diffusion_time_embedding = DiffusionTimeEmbedding(hidden_size)
        self.spatial_rope = SpatialRoPE2D(head_dim)
        self.rope = TemporalRoPE(head_dim, fps=temporal_fps)
        if n_registers > 0:
            self.register_tokens = nn.Parameter(torch.zeros(1, n_registers, 1, 1, hidden_size))
        self.transformer = nn.ModuleList([AdaSTBlock(hidden_size, num_heads, causal) for _ in range(depth)])
        self.head = nn.Linear(hidden_size, in_channels)
        if use_clean_past:
            self.bos = nn.Parameter(torch.zeros(in_channels, input_size, input_size))
        if pose_conditioning:
            self.pose_encoder = nn.Sequential(nn.Linear(9, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size))
            self.pose_init_token = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.controlnet = None
        if controlnet is not None:
            self.controlnet = RobotHintControlNet(
                hidden_size, in_channels, n_registers, num_heads, causal, n_layers=int(controlnet["layers"]),
                canvas=int(controlnet["canvas"]), latent_size=input_size)

    def forward(self, x, t, clean_frames=None, pose=None, robot_hint=None):
        """x (B,F,C,H,V*W) latents noised at per-frame levels t (B,F) -> predicted flow, same shape.
        clean_frames (B,F,C,H,W): frame f receives clean frame f-1 (the last slot is never read; frame 0 gets a
        learned token). pose (B,F,9): camera motion into each frame (slot 0 is replaced by a learned token).
        robot_hint: dict(pts (B,F,N,3) gripper points in world coordinates, nrm (B,F,N,3) their normals,
        K intrinsics of the 256x256 frame, E world->camera (OpenCV), grip (B,F) opening in [0, 1]).
        K (B,3,3) and E (B,4,4) for one camera; K (B,V,3,3) and E (B,V,4,4) for V cameras of the same scene, whose
        latents sit side by side along the width of x (spatial attention spans all views of a frame, each view keeps
        its own 2D RoPE grid, and each view's pose relative to view 0 enters the AdaLN conditioning)."""
        b, f, c, h, wt = x.shape
        V = 1
        if robot_hint is not None and robot_hint["E"].ndim == 4:
            V = robot_hint["E"].shape[1]
            if V == 1:
                robot_hint = {**robot_hint, "K": robot_hint["K"][:, 0], "E": robot_hint["E"][:, 0]}
        assert wt % V == 0, (wt, V)
        w = wt // V
        hw = h * wt                                                   # tokens per frame, all views: order (h, view, w)
        z = self.latent_tokens_proj(x.permute(0, 1, 3, 4, 2))
        if self.use_clean_past:
            past = torch.cat([self.bos[None, None].expand(b, 1, c, h, w).to(x.dtype),
                              clean_frames[:, :-1].to(x.dtype)], dim=1).permute(0, 1, 3, 4, 2)
            z = z + self.past_proj(past)
        z = z.reshape(b, f, hw, self.hidden_size)
        zc = None
        if self.controlnet is not None:
            zc = self.controlnet.embed(x, robot_hint, V).reshape(b, f, hw, self.hidden_size)

        cond = self.diffusion_time_embedding(t.reshape(b * f))
        cond = cond.reshape(b, f, 1, self.hidden_size).expand(b, f, hw, self.hidden_size)
        if self.pose_conditioning:
            pose_emb = self.pose_encoder(pose.to(z.dtype))
            pose_emb = torch.cat([self.pose_init_token.expand(b, 1, -1).to(z.dtype), pose_emb[:, 1:]], dim=1)
            cond = cond + pose_emb[:, :, None]
            if V > 1:                                                 # + each view's pose (view 0 -> exactly 0)
                rel = view_rel9(robot_hint["E"].float()).to(z.dtype)
                dv = self.pose_encoder(rel) - self.pose_encoder(torch.zeros_like(rel))
                cond = cond + dv[:, None, :, None].expand(b, h, V, w, self.hidden_size).reshape(b, 1, hw, -1)

        if self.n_registers > 0:
            regs = self.register_tokens.reshape(1, self.n_registers, 1, self.hidden_size)
            regs = regs.expand(b, self.n_registers, hw, self.hidden_size).to(z.dtype)
            z = torch.cat([regs, z], dim=1)
            cond = torch.cat([torch.zeros_like(regs), cond], dim=1)
            if zc is not None:
                cregs = self.controlnet.register_tokens.reshape(1, self.n_registers, 1, self.hidden_size)
                zc = torch.cat([cregs.expand(b, self.n_registers, hw, self.hidden_size).to(zc.dtype), zc], dim=1)

        t_rope = self.rope(z.shape[1], z.device)
        s_rope = self.spatial_rope(h, w, z.device)
        if V > 1:                                                     # the same (h, w) grid in every view
            s_rope = tuple(r.view(h, 1, w, -1).expand(h, V, w, -1).reshape(hw, -1) for r in s_rope)
        for i, blk in enumerate(self.transformer):
            z = blk(z, cond, t_rope, s_rope)
            if zc is not None and i < self.controlnet.n_layers:      # ControlNet: z += zero_linear(control block i)
                zc = self.controlnet.blocks[i](zc, cond, t_rope, s_rope)
                z = z + self.controlnet.zero_linears[i](zc)
        z = z[:, self.n_registers:].reshape(b, f, h, wt, self.hidden_size)
        return self.head(z).permute(0, 1, 4, 2, 3)
