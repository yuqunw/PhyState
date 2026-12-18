#!/usr/bin/env python
"""Real-video demo: imagine the next frames of a clip in 4D with the Kubric-trained PhyState model.

The first --context frames of the video (square crop, resized to 256x256) are encoded to latents; the world model
predicts the remaining frames one at a time (the camera is assumed static); every pixel of the last observed frame is
tracked through the observed and predicted frames by the 4D decoder (3D position, velocity, visibility, collision);
per-frame point maps are decoded as well, and all latents are decoded to RGB for viewing.

  python demo/run_video.py --ckpt checkpoints/kubric --video clip.mp4 --out outputs/clip
  # the real-world example of the paper's website (box pushed into a bottle)
  python demo/run_video.py --ckpt checkpoints/kubric --video demo/example_box_bottle.mp4 --crop-x0 280 --pad-first 1 \
      --out outputs/example_box_bottle

Writes <out>/sample_<k>.npz (see FIELDS), <out>/sample_<k>.mp4 (real video | PhyState, predicted tracks drawn) and
<out>/sample_<k>.html (4D viewer: every 2nd tracked pixel, real | predicted frames next to it).
Positions are in the OpenCV axes of the (static) camera (x right, y down, z forward), in the model's own scale-free units;
no metric scale is recovered from a single real video. Needs ffmpeg + ffprobe on the PATH.
"""
import argparse
import os
import subprocess
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phystate import PhyState  # noqa: E402
from phystate.viewer import Cloud, jpeg, moving_center, opencv_to_zup, write_viewer  # noqa: E402

FIELDS = """
  context, T          the tracked pixels come from frame context-1; total frames
  observed            frames given to the model (context, or T with --tokenizer-only)
  xy (N,2)            tracked pixels of frame context-1 (x, y)
  input_rgb (T,H,W,3) the real (cropped, resized) frames; frames >= observed were never shown to the model
  pred_rgb (T,H,W,3)  RGB decoded from the latents: frames < observed = observed, >= observed = predicted
  pos, vel (T,N,3)    each tracked pixel's 3D position / velocity at every frame, camera coordinates
  vis, coll (T,N)     visibility and collision probabilities, uint8 0..255
  uv (T,N,2)          its 2D position (pixels)
  fpos, fvel (T,N,3)  per-frame point maps: pixel xy of frame t at time t; fcoll (T,N)
"""


def read_frames(path, start, n, size=256, x0=None):
    """Frames start..start+n-1, square crop (centre, or columns x0..x0+h), LANCZOS to size^2 -> (n,size,size,3) uint8."""
    w, h = (int(x) for x in subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0",
         path]).decode().split(",")[:2])
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", path, "-vf",
                                   f"select='between(n\\,{start}\\,{start + n - 1})'", "-vsync", "0", "-f", "rawvideo",
                                   "-pix_fmt", "rgb24", "-"])
    fr = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)[:n]
    s = min(h, w)
    y0, x0 = (h - s) // 2, ((w - s) // 2 if x0 is None else x0)
    return np.stack([np.asarray(Image.fromarray(f[y0:y0 + s, x0:x0 + s]).resize((size, size), Image.LANCZOS))
                     for f in fr])


def write_mp4(path, real, pred, uv, vis, observed, fps=8, n_tracks=300, seed=0):
    """Side-by-side mp4: real frames | PhyState frames with the predicted 2D tracks of a random subset of pixels."""
    import cv2
    T, H, W = pred.shape[:3]
    rng = np.random.default_rng(seed)
    sel = rng.choice(uv.shape[1], min(n_tracks, uv.shape[1]), replace=False)
    col = (np.stack([np.linspace(0, 179, len(sel)), np.full(len(sel), 220), np.full(len(sel), 255)], 1)
           .astype(np.uint8)[None])
    col = cv2.cvtColor(col, cv2.COLOR_HSV2RGB)[0].tolist()
    S = 2                                                                           # upscale for readability
    frames = []
    for t in range(T):
        a = cv2.resize(real[t], (W * S, H * S), interpolation=cv2.INTER_NEAREST)
        b = cv2.resize(pred[t], (W * S, H * S), interpolation=cv2.INTER_NEAREST).copy()
        for i, j in enumerate(sel):
            pts = [(int(uv[s, j, 0] * S), int(uv[s, j, 1] * S)) for s in range(max(0, t - 5), t + 1)
                   if vis[s, j] > 127]
            for p, q in zip(pts[:-1], pts[1:]):
                cv2.line(b, p, q, col[i], 1, cv2.LINE_AA)
            if pts and vis[t, j] > 127:
                cv2.circle(b, pts[-1], 2, col[i], -1, cv2.LINE_AA)
        for img, txt in ((a, "real" if t >= observed else "real (input)"),
                         (b, "PhyState (predicted)" if t >= observed else "PhyState (input)")):
            cv2.putText(img, f"{txt}  t={t}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        frames.append(np.concatenate([a, b], 1))
    import imageio.v2 as imageio
    imageio.mimwrite(path, frames, fps=fps, codec="libx264", quality=8, macro_block_size=1)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="directory with the Kubric model's tokenizer.pt / dynamics.pt / rgb_decoder.pt")
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=0, help="first video frame")
    ap.add_argument("--frames", type=int, default=24, help="total frames T (observed + predicted, at most 24)")
    ap.add_argument("--context", type=int, default=6, help="observed frames given to the world model (trained with 6)")
    ap.add_argument("--crop-x0", type=int, default=None, help="left column of the square crop (default: centre)")
    ap.add_argument("--pad-first", type=int, default=0, help="repeat the first frame N times at the start")
    ap.add_argument("--samples", default="17",
                    help="comma-separated sampling seeds (default: the website example's); frame j of sample k uses seed 1000k+j")
    ap.add_argument("--steps", type=int, default=50, help="denoising steps per frame")
    ap.add_argument("--stride", type=int, default=1, help="track every stride-th pixel (1 = all 65,536)")
    ap.add_argument("--tokenizer-only", action="store_true",
                    help="no world model: encode all frames and decode the real video's own 4D read-out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    model = PhyState.from_pretrained(a.ckpt)
    T, K, P = a.frames, (a.frames if a.tokenizer_only else a.context), a.pad_first
    rgb = read_frames(a.video, a.start, T - P, x0=a.crop_x0)
    assert len(rgb) == T - P, f"the video has only {len(rgb)} frames from frame {a.start}"
    rgb = np.concatenate([np.repeat(rgb[:1], P, 0), rgb])
    H, W = rgb.shape[1:3]
    z_ctx = model.encode(rgb[:K])                                                    # (K,32,16,16)
    ys, xs = np.mgrid[0:H:a.stride, 0:W:a.stride]
    xy = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float32)
    for k in (["recon"] if a.tokenizer_only else [int(s) for s in a.samples.split(",")]):
        z = z_ctx if a.tokenizer_only else torch.cat(
            [z_ctx, model.rollout(z_ctx, T, poses=None, seed=1000 * k, steps=a.steps, window=K)])
        pred_rgb = model.rgb(z)
        tr = model.tracks(z, xy, t_src=a.context - 1)                                # every kept pixel of the last input frame
        pm = model.point_maps(z, xy)
        u8 = lambda p: (p * 255).astype(np.uint8)                                    # noqa: E731
        name = f"sample_{k}"
        np.savez_compressed(os.path.join(a.out, f"{name}.npz"), context=a.context, observed=K, T=T, xy=xy,
                            input_rgb=rgb, pred_rgb=pred_rgb,
                            pos=tr["xyz"].astype(np.float16), vel=tr["velocity"].astype(np.float16),
                            vis=u8(tr["visible"]), coll=u8(tr["collision"]), uv=tr["uv"].astype(np.float16),
                            fpos=pm["xyz"].astype(np.float16), fvel=pm["velocity"].astype(np.float16),
                            fcoll=u8(pm["collision"]),
                            meta=np.array(repr(dict(video=os.path.basename(a.video), start=a.start, crop_x0=a.crop_x0,
                                                    pad_first=P, context=a.context, sample=k, steps=a.steps))))
        write_mp4(os.path.join(a.out, f"{name}.mp4"), rgb, pred_rgb, tr["uv"], u8(tr["visible"]), K)
        keep = (xy[:, 0] % 2 == 0) & (xy[:, 1] % 2 == 0) if a.stride == 1 else np.ones(len(xy), bool)
        cols = rgb[a.context - 1][xy[keep, 1].astype(int), xy[keep, 0].astype(int)]
        tg = moving_center(opencv_to_zup(tr["xyz"][:, keep]), opencv_to_zup(tr["velocity"][:, keep]), K, 1.0)   # moving objects
        write_viewer(os.path.join(a.out, f"{name}.html"), f"{os.path.basename(a.video)}: {name}",
                     [Cloud("PhyState" if not a.tokenizer_only else "Tokenizer", opencv_to_zup(tr["xyz"][:, keep]), cols,
                            vel=opencv_to_zup(tr["velocity"][:, keep]), coll=tr["collision"][:, keep],
                            frames=[jpeg(np.concatenate([r, p], 1)) for r, p in zip(rgb, pred_rgb)])],
                     observed=K, eye=tg + 1.5 * np.linalg.norm(tg) * np.array([0, -np.cos(0.6), np.sin(0.6)]), target=tg,
                     arrow_min=1.0, vunit="units/s")
        msg = f"[{name}] wrote {a.out}/{name}.npz, .mp4, .html"
        if not a.tokenizer_only:
            err = np.abs(pred_rgb[K:].astype(float) - rgb[K:]).mean()
            msg += f" (mean |pred - real| RGB over predicted frames {err:.1f}/255)"
        print(msg, flush=True)


if __name__ == "__main__":
    main()
