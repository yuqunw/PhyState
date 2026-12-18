"""Gripper motion as pixel-aligned hint maps + the ControlNet branch that feeds them to the dynamics model.

Gripper surface points (world coordinates, every frame) are projected into the 256x256 frame and rasterized onto
a canvas x canvas map (512) with 12 channels per frame, keeping the nearest point per pixel (ties averaged):
    0 occupancy            1 depth, (z - 0.6) / 0.3
    2-4 backward motion (du, dv) / 8 in canvas px and dz * 10 from frame f-1 (0 at frame 0)
    5-7 forward motion to frame f+1 (0 at the last frame)
    8 gripper opening (0 open .. 1 closed)    9-11 surface normal in camera coordinates

ControlNet (after StreamForce): hint -> PixelUnshuffle -> 1x1 conv -> GroupNorm -> ReLU -> 1x1 conv to the latent
channels -> 2x2 average pool to the latent grid, added to the noisy latent that enters a trainable copy of the
first `n_layers` blocks; the output of copy i goes through a zero-initialized linear layer and is added to the
hidden state after base block i.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

HINT_CHANNELS = 12


def rasterize_robot_hint(pts, K, E, grip, nrm, canvas=512, src_res=256):
    """pts, nrm (B,F,N,3) world points / normals, K (B,3,3) intrinsics of the src_res x src_res frame,
    E (B,4,4) world->camera (OpenCV), grip (B,F) -> (B,F,12,canvas,canvas) float32."""
    B, F_, N, _ = pts.shape
    pts, K, E, grip, nrm = pts.float(), K.float(), E.float(), grip.float(), nrm.float()
    R = E[:, :3, :3]
    Pc = torch.einsum("bij,bfnj->bfni", R, pts) + E[:, None, None, :3, 3]
    Nc = torch.einsum("bij,bfnj->bfni", R, nrm)
    z = Pc[..., 2]
    zs = z.clamp_min(1e-6)
    s = canvas / float(src_res)
    u = (K[:, 0, 0, None, None] * Pc[..., 0] / zs + K[:, 0, 2, None, None]) * s
    v = (K[:, 1, 1, None, None] * Pc[..., 1] / zs + K[:, 1, 2, None, None]) * s
    prev = lambda a: torch.cat([a[:, :1], a[:, :-1]], 1)                     # noqa: E731  frame 0 -> itself
    nxt = lambda a: torch.cat([a[:, 1:], a[:, -1:]], 1)                      # noqa: E731  last frame -> itself
    feats = torch.stack([torch.ones_like(z), (z - 0.6) / 0.3,
                         (u - prev(u)) / 8.0, (v - prev(v)) / 8.0, (z - prev(z)) * 10.0,
                         (nxt(u) - u) / 8.0, (nxt(v) - v) / 8.0, (nxt(z) - z) * 10.0,
                         grip[:, :, None].expand(B, F_, N), Nc[..., 0], Nc[..., 1], Nc[..., 2]], -1)   # (B,F,N,C)
    C = feats.shape[-1]
    iu, iv = u.floor().long(), v.floor().long()
    ok = (z > 0.05) & (iu >= 0) & (iu < canvas) & (iv >= 0) & (iv < canvas)
    frame = torch.arange(B * F_, device=pts.device).view(B, F_, 1).expand(B, F_, N)
    idx, zk, fk = ((frame * canvas + iv) * canvas + iu)[ok], z[ok], feats[ok]
    tot = B * F_ * canvas * canvas
    zmin = torch.full((tot,), float("inf"), device=pts.device).scatter_reduce_(0, idx, zk, "amin")
    near = zk <= zmin[idx]                                                   # z-buffer: nearest point(s) per pixel
    idx, fk = idx[near], fk[near]
    acc = torch.zeros(tot, C, device=pts.device).index_add_(0, idx, fk)
    cnt = torch.zeros(tot, device=pts.device).index_add_(0, idx, torch.ones_like(idx, dtype=torch.float32))
    out = acc / cnt.clamp_min(1.0)[:, None]
    out[:, 0] = (cnt > 0).float()
    return out.view(B, F_, canvas, canvas, C).permute(0, 1, 4, 2, 3).contiguous()


class RobotHintControlNet(nn.Module):
    def __init__(self, hidden_size, in_channels, n_registers, num_heads, causal, n_layers=6, canvas=512,
                 latent_size=16, hint_hidden=32):
        super().__init__()
        from .dynamics import AdaSTBlock
        assert canvas % latent_size == 0, (canvas, latent_size)
        self.canvas, self.n_layers = canvas, n_layers
        self.unshuffle = nn.PixelUnshuffle(canvas // latent_size // 2)       # then a 2x2 average pool
        self.input_hint_block = nn.Sequential(
            nn.Conv2d(HINT_CHANNELS * self.unshuffle.downscale_factor ** 2, hint_hidden, 1),
            nn.GroupNorm(2, hint_hidden), nn.ReLU(), nn.Conv2d(hint_hidden, in_channels, 1))
        self.latent_tokens_proj = nn.Linear(in_channels, hidden_size)
        self.register_tokens = nn.Parameter(torch.zeros(1, n_registers, 1, 1, hidden_size)) if n_registers else None
        self.blocks = nn.ModuleList([AdaSTBlock(hidden_size, num_heads, causal) for _ in range(n_layers)])
        self.zero_linears = nn.ModuleList([nn.Linear(hidden_size, hidden_size) for _ in range(n_layers)])

    def encode_hint(self, robot_hint, B, F_, H, W, dtype):
        """robot_hint dict -> latent-space hint (B,F,C,H,W). The hint may cover more frames than x; the first F
        are used."""
        with torch.autocast("cuda", enabled=False):
            hint = rasterize_robot_hint(robot_hint["pts"], robot_hint["K"], robot_hint["E"], robot_hint["grip"],
                                        robot_hint["nrm"], canvas=self.canvas)
        h = self.input_hint_block(self.unshuffle(hint[:, :F_].flatten(0, 1).to(dtype)))
        h = F.avg_pool2d(h, kernel_size=2, stride=2)
        assert h.shape[-2:] == (H, W), (h.shape, H, W)
        return h.unflatten(0, (B, F_))

    def embed(self, x, robot_hint, n_views=1):
        """Tokens of the control branch: the hint is added to the noisy latent x (B,F,C,H,V*W) -> (B,F,H,V*W,D).
        With V > 1 views, K (B,V,3,3) and E (B,V,4,4) hold one camera per view and every view gets its own raster."""
        b, f, c, h, wt = x.shape
        if n_views == 1:
            hint = self.encode_hint(robot_hint, b, f, h, wt, x.dtype)
        else:
            w = wt // n_views
            rh = {k: (v.flatten(0, 1) if k in ("K", "E") else v.repeat_interleave(n_views, 0))
                  for k, v in robot_hint.items()}
            hint = self.encode_hint(rh, b * n_views, f, h, w, x.dtype)
            hint = hint.view(b, n_views, f, c, h, w).permute(0, 2, 3, 4, 1, 5).reshape(b, f, c, h, wt)
        return self.latent_tokens_proj((x + hint).permute(0, 1, 3, 4, 2))
