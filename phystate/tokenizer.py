"""PhyState tokenizer.

A pretrained encoder (DINOv3 ViT-L/16, finetuned) and a channel bottleneck turn every 256x256 frame into a
16x16x32 latent, the state of the dynamics model. A D4RT-style 4D query decoder reads physical quantities out of a
sequence of latents (observed or predicted): a query (u, v, t_src, t_tgt, t_cam) asks where the point seen at pixel
(u, v) of frame t_src is at time t_tgt, in the camera of frame t_cam, how fast it moves, whether it is visible,
and whether it is about to collide.

The query decoder follows D4RT (Zhang et al.) as re-implemented by Open-D4RT
(https://github.com/Lijiaxin0111/Open-d4rt, Apache-2.0). Module names match the released checkpoints, so their
state dicts load with strict=True.

Conventions:
  * frames: float tensors in [0, 1], (B, T, 3, 256, 256); at most 24 frames per decoder call.
  * query times are frame indices times `time_stride` (2.0); `t_src_frame` is the integer source frame.
  * outputs (`xyz_3d`, `velocity`) are in OpenCV camera coordinates of frame t_cam (x right, y down, z forward),
    up to one global scale per clip (the model is trained scale-normalized). `uv_2d` is in [0, 1].
    `visibility` and `collision` are logits.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ----------------------------------------------------------------------------------------------- encoder + bottleneck

class DinoV3Backbone(nn.Module):
    """DINOv3 ViT-L/16 patch features, aggregated over several blocks: mean(post-norm features of
    `aggregation_layers`) + the last listed block's features (the 7-layer aggregation of RAEv2)."""

    def __init__(self, aggregation_layers=(11, 13, 15, 17, 19, 21, 23), patch_size=16):
        super().__init__()
        from dinov3.hub.backbones import dinov3_vitl16
        self.model = dinov3_vitl16(pretrained=False)          # every weight comes from the PhyState checkpoint
        self.aggregation_layers = tuple(int(i) for i in aggregation_layers)
        self.patch_size = patch_size
        self.embed_dim = int(self.model.embed_dim)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, video):
        """video (B,T,3,H,W) in [0,1] -> (B,T,C,H/16,W/16)."""
        b, t, c, h, w = video.shape
        x = (video.reshape(b * t, c, h, w) - self.mean) / self.std
        feats = self.model.get_intermediate_layers(x, n=list(self.aggregation_layers), norm=True)
        tok = torch.stack(feats, dim=0).mean(dim=0) + feats[-1]                   # (BT, N, C)
        return tok.transpose(1, 2).reshape(b, t, self.embed_dim, h // self.patch_size, w // self.patch_size)


class FeatureCodec(nn.Module):
    """Encoder + per-position linear bottleneck. z = W_down (F - mu) is the latent state; f_hat = W_up z + mu."""

    def __init__(self, latent_dim=32, aggregation_layers=(11, 13, 15, 17, 19, 21, 23)):
        super().__init__()
        self.dino = DinoV3Backbone(aggregation_layers)
        cd = self.dino.embed_dim
        self.bottleneck = nn.Conv2d(cd, latent_dim, kernel_size=1)
        self.backmap = nn.Conv2d(latent_dim, cd, kernel_size=1)

    @staticmethod
    def _proj(conv, x):
        b, t = x.shape[:2]
        y = conv(x.reshape(b * t, *x.shape[2:]))
        return y.reshape(b, t, *y.shape[1:])

    def encode(self, video):
        return self._proj(self.bottleneck, self.dino(video))

    def decode(self, z):
        return self._proj(self.backmap, z)


# ----------------------------------------------------------------------------------------------------- 4D decoder

def _ffn(dim, ratio):
    # (Linear, GELU, -, Linear, -): the empty slots held dropout in training; kept so parameter names match
    hidden = int(math.ceil(dim * ratio))
    return nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Identity(), nn.Linear(hidden, dim), nn.Identity())


def sinusoidal_position_embedding(length, dim, device):
    position = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(length, dim, device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


class SelfAttentionBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio):
        super().__init__()
        self.norm_attn = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm_ff = nn.LayerNorm(dim)
        self.ff = _ffn(dim, mlp_ratio)

    def forward(self, x):
        q = self.norm_attn(x)
        x = x + self.attn(q, q, q, need_weights=False)[0]
        return x + self.ff(self.norm_ff(x))


class SceneEncoder(nn.Module):
    """Aggregates the projected feature grids of all frames into scene tokens. Blocks alternate per-frame (local)
    and whole-clip (global) self-attention; the aspect-ratio token joins the global blocks."""

    def __init__(self, dim, num_layers, num_heads, mlp_ratio, max_tokens=6144):
        super().__init__()
        self.dim, self.max_tokens = dim, max_tokens
        self.blocks = nn.ModuleList([SelfAttentionBlock(dim, num_heads, mlp_ratio) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(dim)

    def forward(self, grid, extra_tokens):
        """grid (B,C,T,h,w), extra_tokens (B,1,C) -> scene tokens (B, T*h*w + 1, C)."""
        b, c, t, h, w = grid.shape
        n = t * h * w
        assert n <= self.max_tokens, f"the decoder reads at most {self.max_tokens // (h * w)} frames of {h}x{w} tokens"
        x = grid.flatten(2).transpose(1, 2)
        x = x + sinusoidal_position_embedding(n, self.dim, x.device).unsqueeze(0)
        extra = extra_tokens
        for i, block in enumerate(self.blocks):
            if i % 2 == 0:                                       # local: attention within each frame
                x = block(x.reshape(b * t, h * w, c)).reshape(b, n, c)
            else:                                                # global: the whole clip + the aspect token
                merged = block(torch.cat([x, extra], dim=1))
                x, extra = merged[:, :n], merged[:, n:]
        return self.final_norm(torch.cat([x, extra], dim=1))


class FourierFeatures(nn.Module):
    def __init__(self, num_bands=8):
        super().__init__()
        self.register_buffer("frequencies", 2.0 ** torch.arange(num_bands, dtype=torch.float32) * torch.pi,
                             persistent=False)
        self.output_dim = 2 * (1 + 2 * num_bands)

    def forward(self, uv):
        uv = uv.float()
        x = uv.unsqueeze(-1) * self.frequencies.view(1, 1, 1, -1)
        return torch.cat([uv.unsqueeze(-1), torch.sin(x), torch.cos(x)], dim=-1).flatten(start_dim=2)


def sample_features(feats, u, v, src_frame):
    """Bilinear sample of per-frame feature grids. feats (B,T,C,h,w); u, v (B,M) in [0,1]; src_frame (B,M) long
    -> (B,M,C). Sampled one source frame at a time (same values as one sample per query, less memory)."""
    b_, t_, c_ = feats.shape[:3]
    src_frame = src_frame.clamp(0, t_ - 1)
    out = torch.empty(b_, u.shape[1], c_, device=feats.device, dtype=torch.float32)
    for b in range(b_):
        for f in torch.unique(src_frame[b]).tolist():
            m = src_frame[b] == f
            grid = torch.stack([u[b, m] * 2.0 - 1.0, v[b, m] * 2.0 - 1.0], dim=-1).view(1, 1, -1, 2)
            s = F.grid_sample(feats[b, f][None], grid, mode="bilinear", padding_mode="border", align_corners=True)
            out[b, m] = s[0, :, 0].t().float()
    return out


class QueryEmbedder(nn.Module):
    """Query token = Fourier(u, v) + interpolated time embeddings of (t_src, t_tgt, t_cam) + the latent's feature
    at (u, v) of the source frame."""

    def __init__(self, dim, clip_frames=48, uv_num_bands=8, feat_dim=1024):
        super().__init__()
        self.uv_encoder = FourierFeatures(uv_num_bands)
        self.uv_proj = nn.Linear(self.uv_encoder.output_dim, dim)
        self.t_src_embed = nn.Embedding(clip_frames, dim)
        self.t_tgt_embed = nn.Embedding(clip_frames, dim)
        self.t_cam_embed = nn.Embedding(clip_frames, dim)
        self.dino_proj = nn.Sequential(nn.Linear(feat_dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.out_norm = nn.LayerNorm(dim)

    @staticmethod
    def _interp(embed, t):
        table = embed.weight
        n = table.shape[0]
        t = t.to(table.dtype).clamp(0.0, float(n - 1))
        t0 = torch.floor(t).long()
        t1 = (t0 + 1).clamp(max=n - 1)
        frac = (t - t0.to(table.dtype)).unsqueeze(-1)
        return table[t0] * (1.0 - frac) + table[t1] * frac

    def forward(self, q, feats):
        u, v = q["u"].float(), q["v"].float()
        token = self.uv_proj(self.uv_encoder(torch.stack([u, v], dim=-1)))
        token = token + (self._interp(self.t_src_embed, q["t_src"].float())
                         + self._interp(self.t_tgt_embed, q["t_tgt"].float())
                         + self._interp(self.t_cam_embed, q["t_cam"].float()))
        token = token + self.dino_proj(sample_features(feats, u, v, q["t_src_frame"].long()))
        return self.out_norm(token)


class CrossAttentionBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm_ff = nn.LayerNorm(dim)
        self.ff = _ffn(dim, mlp_ratio)

    def forward(self, x, memory):
        kv = self.norm_kv(memory)
        x = x + self.cross_attn(self.norm_q(x), kv, kv, need_weights=False)[0]
        return x + self.ff(self.norm_ff(x))


class QueryDecoder(nn.Module):
    """Each query cross-attends to the scene tokens independently (no attention between queries)."""

    def __init__(self, dim, num_layers, num_heads, mlp_ratio):
        super().__init__()
        self.blocks = nn.ModuleList([CrossAttentionBlock(dim, num_heads, mlp_ratio) for _ in range(num_layers)])
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, x, memory):
        for block in self.blocks:
            x = block(x, memory)
        return self.out_norm(x)


class Heads(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.xyz_head = nn.Linear(dim, 3)
        self.uv_head = nn.Linear(dim, 2)
        self.visibility_head = nn.Linear(dim, 1)
        self.displacement_head = nn.Linear(dim, 3)
        self.normal_head = nn.Linear(dim, 3)
        self.confidence_head = nn.Linear(dim, 1)
        self.velocity_head = nn.Linear(dim, 3)
        self.collision_head = nn.Linear(dim, 1)

    def forward(self, x):
        return {"xyz_3d": self.xyz_head(x), "uv_2d": self.uv_head(x),
                "visibility": self.visibility_head(x).squeeze(-1), "displacement": self.displacement_head(x),
                "normal": self.normal_head(x), "confidence": self.confidence_head(x).squeeze(-1),
                "velocity": self.velocity_head(x), "collision": self.collision_head(x).squeeze(-1)}


# --------------------------------------------------------------------------------------------------------- model

class PhyStateTokenizer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = dict(cfg)
        enc, dec = cfg["scene_encoder"], cfg["query_decoder"]
        self.time_stride = float(cfg["time_stride"])
        self.feature_codec = FeatureCodec(cfg["latent_dim"], cfg["aggregation_layers"])
        cd = self.feature_codec.dino.embed_dim
        self.dino_in_proj = nn.Linear(cd, enc["dim"])
        self.encoder = SceneEncoder(enc["dim"], enc["layers"], enc["heads"], enc["mlp_ratio"], enc["max_tokens"])
        self.aspect_ratio_proj = nn.Sequential(nn.Linear(1, enc["dim"]), nn.GELU(), nn.Linear(enc["dim"], enc["dim"]))
        self.memory_proj = nn.Linear(enc["dim"], dec["dim"])
        self.query_embedder = QueryEmbedder(dec["dim"], cfg["clip_frames"], cfg["uv_num_bands"], cd)
        self.decoder = QueryDecoder(dec["dim"], dec["layers"], dec["heads"], dec["mlp_ratio"])
        self.heads = Heads(dec["dim"])

    @torch.no_grad()
    def encode(self, video):
        """video (B,T,3,256,256) float in [0,1] -> latents z (B,T,32,16,16). The encoder runs under bf16 autocast (as in
        training); z is returned as float32 holding the bf16 values."""
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.feature_codec.encode(video).float()

    @torch.no_grad()
    def features(self, z):
        """Latents (B,T,32,h,w) -> reconstructed encoder features f_hat (B,T,1024,h,w), float32."""
        return self.feature_codec.decode(z.float())

    def _scene_tokens(self, f_hat, aspect_ratio):
        ar = torch.full((f_hat.shape[0], 1), float(aspect_ratio), device=f_hat.device)
        grid = self.dino_in_proj(f_hat.permute(0, 1, 3, 4, 2)).permute(0, 4, 1, 2, 3).contiguous()
        return self.memory_proj(self.encoder(grid, self.aspect_ratio_proj(ar).unsqueeze(1)))

    def _decode(self, memory, f_hat, queries, chunk):
        n = queries["u"].shape[1]
        out = {}
        for s in range(0, n, chunk or n):
            q = {k: v[:, s:s + (chunk or n)] for k, v in queries.items()}
            for k, v in self.heads(self.decoder(self.query_embedder(q, f_hat), memory)).items():
                out.setdefault(k, []).append(v.float())
        return {k: torch.cat(v, dim=1) for k, v in out.items()}

    @torch.no_grad()
    def scene_tokens(self, f_hat, aspect_ratio=1.0):
        """f_hat (B,T,1024,h,w) -> scene tokens (bf16 autocast). aspect_ratio = W/H of the original frames before they
        were resized to 256x256 (1.0 for square crops)."""
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self._scene_tokens(f_hat, aspect_ratio)

    @torch.no_grad()
    def decode_queries(self, memory, f_hat, queries, chunk=None):
        """queries: dict of (B,M) tensors u, v, t_src, t_tgt, t_cam, t_src_frame -> dict of (B,M,...) float32 outputs.
        Queries never attend to each other, so chunking only bounds memory; under bf16 autocast, however, the rounding
        depends on the number of queries per call (~1 cm). chunk=None decodes all queries in one call (the paper's
        Kubric evaluation); the DROID evaluation uses chunks of 8,192."""
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self._decode(memory, f_hat, queries, chunk)

    @torch.no_grad()
    def query(self, z, queries, aspect_ratio=1.0, chunk=None):
        """Latents z (B,T,32,16,16), observed or predicted, + queries -> head outputs. The scene tokens are built from
        all T latents jointly (at most 24 frames)."""
        f_hat = self.features(z)
        return self.decode_queries(self.scene_tokens(f_hat, aspect_ratio), f_hat, queries, chunk)

    @torch.no_grad()
    def perceive(self, video, queries, aspect_ratio=1.0, chunk=None):
        """Read-out straight from RGB frames, without the dynamics model: encoder, bottleneck, backmap and 4D decoder in
        one bf16 autocast region (the paper's tokenizer / perception rows)."""
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f_hat = self.feature_codec.decode(self.feature_codec.encode(video))
            return self._decode(self._scene_tokens(f_hat, aspect_ratio), f_hat, queries, chunk)


# ------------------------------------------------------------------------------------------------------- queries

def track_queries(xy, t_src, num_frames, height, width, time_stride=2.0, device="cuda"):
    """Track the pixels xy (M,2) (x, y in pixels of frame t_src) through all frames, each frame in its own camera.
    Point-major order: entry m * T + t is point m at frame t."""
    xy = torch.as_tensor(xy, dtype=torch.float32)
    m, t = len(xy), num_frames
    tt = torch.arange(t, dtype=torch.float32).repeat(m)
    q = {"u": (xy[:, 0] / (width - 1)).clamp(0, 1).repeat_interleave(t),
         "v": (xy[:, 1] / (height - 1)).clamp(0, 1).repeat_interleave(t),
         "t_src": torch.full_like(tt, t_src * time_stride), "t_tgt": tt * time_stride, "t_cam": tt * time_stride,
         "t_src_frame": torch.full_like(tt, t_src)}
    return {k: v[None].to(device) for k, v in q.items()}


def frame_queries(xy, num_frames, height, width, time_stride=2.0, device="cuda"):
    """Every frame's own pixels xy (M,2) at its own time (per-frame point maps). Frame-major order: entry t * M + m."""
    xy = torch.as_tensor(xy, dtype=torch.float32)
    m, t = len(xy), num_frames
    tt = torch.arange(t, dtype=torch.float32).repeat_interleave(m)
    q = {"u": (xy[:, 0] / (width - 1)).clamp(0, 1).repeat(t), "v": (xy[:, 1] / (height - 1)).clamp(0, 1).repeat(t),
         "t_src": tt * time_stride, "t_tgt": tt * time_stride, "t_cam": tt * time_stride, "t_src_frame": tt}
    return {k: v[None].to(device) for k, v in q.items()}
