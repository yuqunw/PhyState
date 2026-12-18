#!/usr/bin/env python
"""PhyState predictions on the Kubric evaluation scenes (GPU) -> <out>/pred/<scene>.npz and, with --rgb, <out>/rgb/.

Rows (all read out for the same query points, scene.query_points: object points, then floor points, picked in frame 3
and followed through all 24 frames, every query in one decoder call):
  perc    tokenizer: encoder, bottleneck and 4D decoder on the real video (24 frames)
  gen_k   world-model sample k: the latents of the 4 observed frames, then frames 4-23 predicted one at a time from a
          context window growing to 6 frames (50 Euler steps, fp32, conditioned on the camera motion of every frame,
          noise seed 100000 x scene + 1000 x k + frame), read out by the 4D decoder from all 24 latents
The decoder's 3D outputs (camera of each frame, OpenCV axes, one unknown scale per clip) go to Kubric world coordinates
with the known camera, after one scale per clip fitted on the ground truth of the observed frames:
s = argmin |s p - g|^2 over every query point of frames 0-3 (camera coordinates).
--rgb also decodes RGB for FID: `recon` (the tokenizer latents of the real video) and every gen_k.

    python kubric/eval/infer.py --pack data/kubric_eval --ckpt checkpoints/kubric \
        --scenes kubric/eval/scenes.txt --out results/kubric --rows perc,gen_0,gen_1,gen_2 --rgb [--shard 0 --nshards 8]

pred/<scene>.npz: sel, gsel (query points, indices into the scene's tracks), K, rows (JSON list), edge_margin, ctx_max,
and per row <row>__pos (24,M,3) world m, <row>__vel (24,M,3) world m/s, <row>__coll, <row>__vis (24,M) collision /
visibility probabilities, <row>__uv (24,M,2) pixels, <row>__scale (the clip scale s); M = len(sel) + len(gsel).
rgb/<scene>.npz: per row (24,256,256,3) uint8. Scenes whose files already hold every requested row are skipped; rows
already in a file that were not requested are kept.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # repo root
from phystate import PhyState, rel9, track_queries                                                     # noqa: E402
from scene import K, QUERY_FRAME, T, load_scene, query_points                                           # noqa: E402

WINDOW, STEPS = 6, 50                       # world-model context window (frames) and Euler steps per frame
FLIP = np.array([1.0, -1.0, -1.0])           # OpenCV camera axes -> Kubric (Blender) camera axes


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def to_world(out, M, W, H, Rcw, gt_cam):
    """Decoder outputs (numpy, point-major M*T) -> world positions / velocities (T,M,3), collision / visibility
    probabilities (T,M), pixels (T,M,2) and the clip scale (fitted on frames 0..K-1)."""
    xyz = out["xyz_3d"].reshape(M, T, 3).astype(np.float64) * FLIP
    vel = out["velocity"].reshape(M, T, 3).astype(np.float64) * FLIP
    pc, gc = xyz[:, :K].reshape(-1, 3), gt_cam[:, :K].reshape(-1, 3)
    s = float((pc * gc).sum() / max((pc * pc).sum(), 1e-12))
    xyz *= s
    vel *= s
    R = Rcw[:, :3, :3]
    pos_w = np.einsum("tij,mtj->tmi", R, xyz) + Rcw[:, None, :3, 3]
    vel_w = np.einsum("tij,mtj->tmi", R, vel)
    coll = sigmoid(out["collision"].reshape(M, T).T.astype(np.float64))
    vis = sigmoid(out["visibility"].reshape(M, T).T.astype(np.float64))
    uv = out["uv_2d"].reshape(M, T, 2).transpose(1, 0, 2) * np.array([W - 1, H - 1])
    return dict(pos=pos_w.astype(np.float32), vel=vel_w.astype(np.float32), coll=coll.astype(np.float32),
                vis=vis.astype(np.float32), uv=uv.astype(np.float32), scale=np.float32(s))


@torch.no_grad()
def predict(model, sc, name, rows, rgb_rows):
    """-> (sel, gsel, {row: arrays}, {rgb row: (T,256,256,3) uint8}) for one scene, or None if nothing to score."""
    q = query_points(sc, name)
    if q is None:
        return None
    sel, _, gsel = q
    dev = model.device
    qidx = np.concatenate([sel, gsel]).astype(int)
    M = len(qidx)
    H, W = (int(x) for x in sc["resolution"])
    Rcw = sc["matrix_world"].astype(np.float64)
    Rwc = np.linalg.inv(Rcw)
    traj = sc["traj_3d"]
    gt = np.concatenate([traj[sel].astype(np.float64).transpose(1, 0, 2),
                         traj.astype(np.float64)[gsel].transpose(1, 0, 2)], axis=1)       # (T,M,3) world
    gt_cam = np.einsum("tij,tmj->mti", Rwc[:, :3, :3], gt) + Rwc[None, :, :3, 3]
    queries = track_queries(sc["coords"][qidx, QUERY_FRAME], QUERY_FRAME, T, H, W, model.time_stride, dev)
    video = torch.from_numpy(sc["video"]).float().div_(255.0)[None].to(dev)                # (1,T,3,H,W)
    readout = lambda out: to_world({k: v[0].cpu().numpy() for k, v in out.items()}, M, W, H, Rcw, gt_cam)  # noqa: E731
    pred, rgb = {}, {}
    if "perc" in rows:
        pred["perc"] = readout(model.tokenizer.perceive(video, queries, chunk=None))
    gens = [int(r.split("_")[1]) for r in rows if r.startswith("gen_")]
    if gens or rgb_rows:
        # tokenizer latents of the real video; the paper's runs read them from a float16 cache, hence the rounding
        z = model.tokenizer.encode(video)[0].half().float()
        z_ctx = model.unstandardize(model.standardize(z[:K]))      # the context as the world model sees it
        poses = rel9(sc["matrix_world"])
        for k in gens:
            z_gen = model.rollout(z[:K], T, poses=poses, seed=100000 * int(name) + 1000 * k, steps=STEPS, window=WINDOW)
            z_all = torch.cat([z_ctx, z_gen])
            pred[f"gen_{k}"] = readout(model.query(z_all, queries, chunk=None))
            if f"gen_{k}" in rgb_rows:
                rgb[f"gen_{k}"] = model.rgb(z_all)
        if "recon" in rgb_rows:
            rgb["recon"] = model.rgb(z)
    return sel, gsel, pred, rgb


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True, help="evaluation pack directory (scenes/, gso/)")
    ap.add_argument("--ckpt", required=True, help="model directory (tokenizer.pt, dynamics.pt, rgb_decoder.pt)")
    ap.add_argument("--scenes", required=True, help="scene list file")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", default="perc,gen_0", help="perc and/or gen_<k> (world-model sample k)")
    ap.add_argument("--rgb", action="store_true", help="also decode RGB: recon and every requested gen_k")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    rows = a.rows.split(",")
    assert all(r == "perc" or (r.startswith("gen_") and r[4:].isdigit()) for r in rows), rows
    rgb_rows = (["recon"] + [r for r in rows if r.startswith("gen_")]) if a.rgb else []
    names = open(a.scenes).read().split()[a.shard::a.nshards]
    for d in ("pred", "rgb") if a.rgb else ("pred",):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    model = PhyState.from_pretrained(a.ckpt, rgb_decoder=a.rgb)
    for i, name in enumerate(names):
        pp, rp = os.path.join(a.out, "pred", f"{name}.npz"), os.path.join(a.out, "rgb", f"{name}.npz")
        old = dict(np.load(pp)) if os.path.exists(pp) else {}
        old_rgb = dict(np.load(rp)) if a.rgb and os.path.exists(rp) else {}
        have = json.loads(str(old["rows"])) if old else []
        if set(rows) <= set(have) and set(rgb_rows) <= set(old_rgb):
            continue
        t1 = time.time()
        res = predict(model, load_scene(a.pack, name), name, rows, rgb_rows)
        if res is None:
            print(f"  [{i + 1}/{len(names)}] {name}: no object to score, skipped", flush=True)
            continue
        sel, gsel, pred, rgb = res
        if old:
            assert (old["sel"] == sel).all() and (old["gsel"] == gsel).all(), f"{name}: query points differ from {pp}"
        out = {k: v for k, v in old.items() if k.split("__")[0] in set(have) - set(pred)}
        out.update({f"{r}__{k}": v for r, d in pred.items() for k, v in d.items()})
        np.savez_compressed(pp, sel=sel, gsel=gsel, K=K, rows=json.dumps(sorted(set(have) | set(pred))), edge_margin=1,
                            ctx_max=WINDOW, **out)
        if a.rgb:
            np.savez_compressed(rp, **{**old_rgb, **rgb})
        print(f"  [{i + 1}/{len(names)}] {name} M={len(sel) + len(gsel)} rows={sorted(pred)} {time.time() - t1:.0f}s",
              flush=True)


if __name__ == "__main__":
    main()
