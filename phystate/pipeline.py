"""Load a released PhyState model and run it: frames -> latents -> future latents -> 4D read-out / RGB.

    from phystate import PhyState
    model = PhyState.from_pretrained("checkpoints/kubric")          # tokenizer.pt, dynamics.pt, rgb_decoder.pt
    z = model.encode(frames)                                         # (T,32,16,16)
    z_future = model.rollout(z[:6], num_frames=24)                   # camera-controlled model (static camera here)
    out = model.tracks(torch.cat([z[:6], z_future]), xy, t_src=5)    # 3D tracks, velocity, visibility, collision
    rgb = model.rgb(z_future)                                        # uint8 frames
"""
import os

import numpy as np
import torch

from .dynamics import FactorizedDiT
from .rgb_decoder import RGBDecoder
from .sampling import generate_jointly, rollout_autoregressive
from .tokenizer import PhyStateTokenizer, frame_queries, track_queries

FORMAT = "phystate-v1"
OPENCV_TO_OPENGL = (1.0, -1.0, -1.0)


def _load(path, kind):
    blob = torch.load(os.path.join(path, f"{kind}.pt"), map_location="cpu", weights_only=True)
    assert blob.get("format") == FORMAT and blob.get("kind") == kind, f"{path}/{kind}.pt is not a {FORMAT} {kind}"
    return blob


def to_video(frames, device):
    """(T,H,W,3) uint8 or (T,3,H,W) float in [0,1] (numpy or torch) -> (1,T,3,H,W) float in [0,1] on device."""
    x = torch.as_tensor(np.asarray(frames) if not torch.is_tensor(frames) else frames)
    if x.dtype == torch.uint8:
        x = x.permute(0, 3, 1, 2).float().div_(255.0)
    return x.float()[None].to(device)


class PhyState:
    """One released model: tokenizer (encoder + bottleneck + 4D decoder), dynamics model and RGB decoder.
    Latents z are raw tokenizer latents (T,32,16,16); the dynamics model works on standardized latents internally."""

    def __init__(self, tokenizer, dynamics, latent_mean, latent_std, rgb_decoder=None, info=None):
        self.tokenizer, self.dynamics, self.rgb_decoder = tokenizer, dynamics, rgb_decoder
        self.latent_mean, self.latent_std = latent_mean, latent_std
        self.info = dict(info or {})

    @classmethod
    def from_pretrained(cls, path, device="cuda", rgb_decoder=True):
        tb, db = _load(path, "tokenizer"), _load(path, "dynamics")
        tok = PhyStateTokenizer(tb["config"])
        tok.load_state_dict(tb["state_dict"])
        dyn = FactorizedDiT(**db["config"])
        dyn.load_state_dict(db["state_dict"])
        rgb = None
        if rgb_decoder:
            rb = _load(path, "rgb_decoder")
            rgb = RGBDecoder(**rb["config"])
            rgb.load_state_dict(rb["state_dict"])
            rgb = rgb.to(device).eval()
        info = {k: v for k, v in db.items() if k not in ("state_dict", "latent_mean", "latent_std")}
        return cls(tok.to(device).eval(), dyn.to(device).eval(), db["latent_mean"].to(device),
                   db["latent_std"].to(device), rgb, info)

    # ------------------------------------------------------------------------------------------------------- basics
    @property
    def device(self):
        return self.latent_mean.device

    @property
    def time_stride(self):
        return self.tokenizer.time_stride

    @property
    def sampling(self):
        return self.info["sampling"]

    def standardize(self, z):
        return (z - self.latent_mean) / self.latent_std

    def unstandardize(self, x):
        return x * self.latent_std + self.latent_mean

    @torch.no_grad()
    def encode(self, frames):
        """256x256 frames (T,256,256,3) uint8 or (T,3,256,256) float in [0,1] -> latents (T,32,16,16)."""
        return self.tokenizer.encode(to_video(frames, self.device))[0]

    # ------------------------------------------------------------------------------------------------------ dynamics
    @torch.no_grad()
    def rollout(self, z_ctx, num_frames, poses=None, seed=0, steps=None, window=None):
        """Camera-controlled (Kubric) model. z_ctx (K,32,16,16) latents of the observed frames -> latents of frames
        K..num_frames-1, predicted one at a time from pure noise given the last `window` (default 6) frames.
        poses (num_frames,9): camera motion into every frame (phystate.camera.rel9); None = static camera.
        Frame j uses noise seed `seed + j`. Runs in fp32, as in the paper."""
        s = self.sampling
        assert s["mode"] == "autoregressive", "this model generates jointly: use generate()"
        x = rollout_autoregressive(self.dynamics, self.standardize(z_ctx.float()), num_frames,
                                   None if poses is None else torch.as_tensor(poses, dtype=torch.float32).to(self.device),
                                   window or s["window"], steps or s["steps"], self.info["time_shift"], seed)
        return self.unstandardize(x)

    @torch.no_grad()
    def generate(self, z0, robot_hint, num_frames=None, steps=None, noise=None, generator=None):
        """Robot (DROID + PGND) model. z0 (B,32,16,V*16) latents of the observed first frame (V camera views side by side)
        -> (B,num_frames,32,16,V*16) latents: frame 0 = z0, frames 1.. generated jointly under the gripper hint
        (see phystate.robot_hint; K, E per view). Runs under bf16 autocast, as in the paper."""
        s = self.sampling
        assert s["mode"] == "joint", "this model is autoregressive: use rollout()"
        x = generate_jointly(self.dynamics, self.standardize_wide(z0.float()), num_frames or s["frames"], robot_hint,
                             steps or s["steps"], self.info["time_shift"], noise, generator)
        return self.unstandardize_wide(x)

    def standardize_wide(self, z):
        """Standardize latents whose width holds V views side by side (statistics are per view position)."""
        V = z.shape[-1] // self.latent_mean.shape[-1]
        return (z - self.latent_mean.repeat(1, 1, V)) / self.latent_std.repeat(1, 1, V)

    def unstandardize_wide(self, x):
        V = x.shape[-1] // self.latent_mean.shape[-1]
        return x * self.latent_std.repeat(1, 1, V) + self.latent_mean.repeat(1, 1, V)

    # ------------------------------------------------------------------------------------------------------ read-out
    @torch.no_grad()
    def query(self, z, queries, aspect_ratio=1.0, chunk=8192):
        """Raw 4D decoder outputs for latents z (T,32,16,16) and a query dict (see phystate.tokenizer)."""
        return self.tokenizer.query(z[None].float(), queries, aspect_ratio, chunk)

    @torch.no_grad()
    def tracks(self, z, xy, t_src=0, aspect_ratio=1.0, chunk=8192, height=256, width=256):
        """Follow pixels xy (M,2) of frame t_src through all T frames of z (observed and/or predicted latents).
        Returns numpy dict, each (T,M,...): xyz (camera of each frame, OpenCV axes, scale-free units), velocity (same
        axes, per frame time unit), uv (pixels), visible and collision (probabilities)."""
        T = z.shape[0]
        out = self.query(z, track_queries(xy, t_src, T, height, width, self.time_stride, self.device), aspect_ratio, chunk)
        M = len(xy)
        f = lambda a: a[0].reshape(M, T, *a.shape[2:]).transpose(0, 1).cpu().numpy()   # noqa: E731
        return dict(xyz=f(out["xyz_3d"]), velocity=f(out["velocity"]),
                    uv=f(out["uv_2d"]) * np.array([width - 1, height - 1], np.float32),
                    visible=f(torch.sigmoid(out["visibility"])), collision=f(torch.sigmoid(out["collision"])))

    @torch.no_grad()
    def point_maps(self, z, xy, aspect_ratio=1.0, chunk=8192, height=256, width=256):
        """Per-frame point maps: pixels xy (M,2) of every frame at its own time, in its own camera. Numpy dict (T,M,...)."""
        T, M = z.shape[0], len(xy)
        out = self.query(z, frame_queries(xy, T, height, width, self.time_stride, self.device), aspect_ratio, chunk)
        f = lambda a: a[0].reshape(T, M, *a.shape[2:]).cpu().numpy()                     # noqa: E731
        return dict(xyz=f(out["xyz_3d"]), velocity=f(out["velocity"]), collision=f(torch.sigmoid(out["collision"])))

    @torch.no_grad()
    def rgb(self, z, batch=8):
        """Latents (T,32,16,16) -> uint8 RGB (T,256,256,3), for visualization."""
        assert self.rgb_decoder is not None, "loaded without the RGB decoder"
        return self.rgb_decoder.decode(self.tokenizer.features(z.float().to(self.device)[None])[0], batch=batch)
