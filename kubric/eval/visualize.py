#!/usr/bin/env python
"""One Kubric evaluation scene in 4D: PhyState's prediction next to the tokenizer's read-out of the real video.

The model sees frames 0-3 and predicts frames 4-23 (world-model sample k, as infer.py). Every 2nd pixel of frame 3 is
tracked through all 24 frames in world coordinates and written to an interactive viewer (velocity arrows, predicted
collisions, decoded RGB next to the 3D view). The default scene is scene 1 of the paper's supplementary material.

    python kubric/eval/visualize.py --pack data/kubric_eval --ckpt checkpoints/kubric --scene 000736 --out kubric_000736.html
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # repo root
from phystate import PhyState, rel9                                                                  # noqa: E402
from phystate.viewer import Cloud, jpeg, moving_center, write_viewer                                             # noqa: E402
from infer import FLIP, STEPS, WINDOW                                                                # noqa: E402
from scene import K, QUERY_FRAME, T, load_scene, query_points                                        # noqa: E402


def to_world(tr, s, Rcw):
    """model.tracks output (camera of each frame, OpenCV axes) and clip scale s -> world positions, velocities."""
    R = Rcw[:, :3, :3]
    pos = np.einsum("tij,tmj->tmi", R, s * tr["xyz"] * FLIP) + Rcw[:, None, :3, 3]
    vel = np.einsum("tij,tmj->tmi", R, s * tr["velocity"] * FLIP)
    return pos.astype(np.float32), vel.astype(np.float32)


def clip_scale(model, z, sc, name):
    """One scale per clip, fitted on the ground truth of the scene's query points in frames 0-3 (as infer.py)."""
    sel, _, gsel = query_points(sc, name)
    idx = np.concatenate([sel, gsel]).astype(int)
    tr = model.tracks(z, sc["coords"][idx, QUERY_FRAME], t_src=QUERY_FRAME)
    Rwc = np.linalg.inv(sc["matrix_world"].astype(np.float64))
    gt = np.einsum("tij,mtj->tmi", Rwc[:, :3, :3], sc["traj_3d"][idx].astype(np.float64)) + Rwc[:, None, :3, 3]
    p, g = (tr["xyz"][:K] * FLIP).reshape(-1, 3), gt[:K].reshape(-1, 3)
    return float((p * g).sum() / (p * p).sum())


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--scene", default="000736")
    ap.add_argument("--sample", type=int, default=0, help="world-model sample k (seed as infer.py)")
    ap.add_argument("--stride", type=int, default=2, help="track every stride-th pixel of frame 3")
    ap.add_argument("--out", required=True, help="output .html")
    a = ap.parse_args()
    model = PhyState.from_pretrained(a.ckpt)
    sc = load_scene(a.pack, a.scene)
    video = sc["video"]                                                           # (24,3,256,256) uint8
    Rcw = sc["matrix_world"].astype(np.float64)
    z = model.encode(video.transpose(0, 2, 3, 1)).half().float()                  # the paper's runs read fp16 latents
    z_ctx = model.unstandardize(model.standardize(z[:K]))
    z_gen = model.rollout(z[:K], T, poses=rel9(Rcw), seed=100000 * int(a.scene) + 1000 * a.sample, steps=STEPS,
                          window=WINDOW)
    z_all = torch.cat([z_ctx, z_gen])
    ys, xs = np.mgrid[0:256:a.stride, 0:256:a.stride]
    xy = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float32)
    rgb = video[QUERY_FRAME].transpose(1, 2, 0)[ys.ravel(), xs.ravel()]
    clouds = []
    for name, lat, frames in ((f"PhyState (sample {a.sample})", z_all, model.rgb(z_all)),
                              ("Real video (tokenizer)", z, video.transpose(0, 2, 3, 1))):
        tr = model.tracks(lat, xy, t_src=QUERY_FRAME)
        pos, vel = to_world(tr, clip_scale(model, lat, sc, a.scene), Rcw)
        clouds.append(Cloud(name, pos, rgb, vel=vel, coll=tr["collision"], frames=[jpeg(f) for f in frames]))
    # start view: from the first camera's side, 28 degrees above the scene, aimed at the moving objects
    tg = moving_center(clouds[0].pos, clouds[0].vel, K, 0.5)
    h = Rcw[0, :2, 3] - tg[:2]
    h /= np.linalg.norm(h)
    d, el = 1.1 * np.linalg.norm(Rcw[0, :3, 3] - tg), np.deg2rad(28)
    write_viewer(a.out, f"Kubric scene {a.scene}: frames 0-3 observed, 4-23 predicted", clouds, observed=K,
                 eye=tg + d * np.r_[np.cos(el) * h, np.sin(el)], target=tg, vunit="m/s")
    print(f"wrote {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
