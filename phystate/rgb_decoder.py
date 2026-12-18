"""RGB decoder: reconstructed encoder features f_hat (B,1024,16,16) -> RGB (B,3,256,256) in [0,1].

A ViT-MAE-style decoder (28 layers, width 1152) in the layout of the RAE decoders
(Zheng et al., "Diffusion Transformers with Representation Autoencoders", and RAEv2). The released weights were
initialized from the RAEv2 ViT-XL decoder and finetuned on PhyState's features; see the licence note in the
README. Used for visualization and the appearance (FID) metric only: the 4D outputs never go through RGB.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _SelfAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads, self.hd = heads, dim // heads
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)

    def _split(self, x):
        return x.view(x.shape[:-1] + (self.heads, self.hd)).permute(0, 2, 1, 3)

    def forward(self, x):
        q = self._split(self.query(x))
        k = self._split(self.key(x))
        v = self._split(self.value(x))
        p = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.hd), dim=-1)
        y = torch.matmul(p, v).permute(0, 2, 1, 3).contiguous()
        return y.view(y.shape[:-2] + (self.heads * self.hd,))


class _Dense(nn.Module):
    def __init__(self, din, dout):
        super().__init__()
        self.dense = nn.Linear(din, dout)


class _Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.attention = _SelfAttention(dim, heads)
        self.output = _Dense(dim, dim)


class _Layer(nn.Module):
    def __init__(self, dim, heads, mlp, eps):
        super().__init__()
        self.attention = _Attention(dim, heads)
        self.intermediate = _Dense(dim, mlp)
        self.output = _Dense(mlp, dim)
        self.layernorm_before = nn.LayerNorm(dim, eps=eps)
        self.layernorm_after = nn.LayerNorm(dim, eps=eps)

    def forward(self, x):
        x = self.attention.output.dense(self.attention.attention(self.layernorm_before(x))) + x
        return self.output.dense(F.gelu(self.intermediate.dense(self.layernorm_after(x)))) + x


class RGBDecoder(nn.Module):
    def __init__(self, in_dim=1024, dim=1152, depth=28, heads=16, mlp=4096, patch_size=16, num_patches=256,
                 eps=1e-12):
        super().__init__()
        self.patch_size, self.grid = patch_size, int(math.isqrt(num_patches))
        self.decoder_embed = nn.Linear(in_dim, dim)
        self.register_buffer("decoder_pos_embed", torch.zeros(1, num_patches + 1, dim))   # fixed 2D sin-cos table
        self.decoder_layers = nn.ModuleList([_Layer(dim, heads, mlp, eps) for _ in range(depth)])
        self.decoder_norm = nn.LayerNorm(dim, eps=eps)
        self.decoder_pred = nn.Linear(dim, patch_size ** 2 * 3)
        self.trainable_cls_token = nn.Parameter(torch.zeros(1, 1, dim))

    def forward(self, f_hat):
        """f_hat (B,1024,h,w) -> RGB (B,3,h*16,w*16), unclamped."""
        b, c, h, w = f_hat.shape
        x = self.decoder_embed(f_hat.view(b, c, h * w).transpose(1, 2))
        x = torch.cat([self.trainable_cls_token.expand(b, -1, -1), x], dim=1) + self.decoder_pos_embed
        for layer in self.decoder_layers:
            x = layer(x)
        x = self.decoder_pred(self.decoder_norm(x))[:, 1:]
        p = self.patch_size
        x = x.reshape(b, h, w, p, p, 3)
        return torch.einsum("nhwpqc->nchpwq", x).reshape(b, 3, h * p, w * p)

    @torch.no_grad()
    def decode(self, f_hat, batch=8):
        """f_hat (T,1024,16,16) float32 -> uint8 RGB (T,256,256,3), decoded `batch` frames at a time under bf16
        autocast (the batch size changes the bf16 rounding; the paper's numbers use 8)."""
        out = []
        for i in range(0, f_hat.shape[0], batch):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = self(f_hat[i:i + batch])
            out.append((y.float().clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8))
        return np.concatenate(out, 0)
