#!/usr/bin/env python
"""PhyState on DROID: the paper's DROID table (MoRE object points of the PointWorld-DROID test set).

Per test clip the robot model sees the first frame of every camera (as tokenizer latents) and the gripper motion of
the whole clip, and generates frames 1-10 of all cameras jointly. The 4D decoder then follows every annotated point of
frame 0 through the generated frames, in its camera. Like PointWorld, predictions are anchored at the ground-truth
frame-0 position: p_t = p_0 + s R^T (x_t - x_0), with one depth scale per camera, s = median GT depth / median predicted
depth over all of that camera's points. Errors are 3D distances over the scored entries of the MoRE object points
(frames 1-10), averaged per clip and then over clips, in three groups:
    All     every scored object entry
    Static  entries of points that do not really move
    Moving  entries of points that really move (> 2 cm from their frame-0 position at some annotated frame)
plus the share of entries (pooled over clips) with an error below 0.5 / 1 / 2 / 5 / 10 cm.

    python droid/eval.py --pack data/droid_eval --ckpt checkpoints/droid --out results/droid            # PhyState, 1 GPU
    python droid/eval.py --pack data/droid_eval --ckpt checkpoints/droid --out results/droid_s1 --seed-offset 1
    python droid/eval.py --pack data/droid_eval --static --out results/droid_static                     # no motion, CPU

Writes <out>/per_clip.json (one row per clip) and <out>/table.json, and prints the table.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FORMAT = "phystate-droid-eval-v1"
ACC = (0.005, 0.01, 0.02, 0.05, 0.10)          # accuracy thresholds, metres
GROUPS = ("all", "static", "moving")           # the paper's column order
ASPECT = 320 / 180                             # DROID frames are 16:9, squashed to 256x256
CHUNK = 8192                                   # queries per decoder call, as in the paper
FIELDS = """
  serials (V,)                 camera serials; the V views sit side by side in this order
  seed ()                      sampling seed of the clip (+ 100000 * --seed-offset)
  z0 (V,32,16,16) fp16         tokenizer latent of frame 0 of every view
  rgb0_jpeg, rgb0_offsets      frame 0 of every view (the full frame squashed to 256x256) as the JPEG the latent was
                               encoded from; view v = rgb0_jpeg[offsets[v]:offsets[v+1]] (not used by this script)
  K (V,3,3), E (V,4,4)         intrinsics of the 256x256 frame, world -> camera (OpenCV axes)
  gripper_pts, gripper_nrm     (11,500,3) fp16 gripper surface points and normals, world coordinates, every frame
  grip (11,)                   gripper position (0 open .. 1 closed)
  query_pts (M,3)              frame-0 world positions of all annotated points of each read-out view (views concatenated)
  query_count (V,)             query points per view (0 = the view has no scored point and is not read out)
  obj_view, obj_query (P,)     scored object point -> its view, its index among that view's query points
  gt (11,P,3)                  ground-truth world tracks of the scored object points (metres)
  scored (11,P) bool           entries that count (never frame 0)
  moving (P,) bool             the point really moves (> 2 cm from frame 0 at an annotated frame)
"""


def load_pack(path):
    """Yield one dict per clip (see FIELDS)."""
    meta = json.load(open(os.path.join(path, "meta.json")))
    assert meta["format"] == FORMAT, f"{path} is not a {FORMAT} pack"
    for f in meta["files"]:
        with np.load(os.path.join(path, f)) as z:
            for key in z["keys"]:
                yield {"key": str(key), **{k.split("/", 1)[1]: z[k] for k in z.files if k.startswith(f"{key}/")}}


def project(p, K, E):
    """World points (M,3) -> pixels (M,2) of the 256x256 frame (float64, as the paper's run)."""
    p, K, E = p.double(), K.double(), E.double()
    c = p @ E[:3, :3].T + E[:3, 3]
    return torch.stack([K[0, 0] * c[:, 0] / c[:, 2] + K[0, 2], K[1, 1] * c[:, 1] / c[:, 2] + K[1, 2]], -1)


def track_frame0(model, z, uv):
    """Latents z (T,32,16,16) of one view, uv (M,2) in [0,1] of frame 0 -> 3D positions (T,M,3) in the camera of each
    frame (point-major queries, decoded in chunks of CHUNK)."""
    T, M = z.shape[0], len(uv)
    tt = torch.arange(T, device=z.device, dtype=torch.float32).repeat(M) * model.time_stride
    zero = torch.zeros(1, M * T, device=z.device)
    q = {"u": uv[:, 0].repeat_interleave(T)[None], "v": uv[:, 1].repeat_interleave(T)[None], "t_src": zero,
         "t_tgt": tt[None], "t_cam": tt[None], "t_src_frame": zero}
    return model.query(z, q, aspect_ratio=ASPECT, chunk=CHUNK)["xyz_3d"][0].view(M, T, 3).transpose(0, 1)


def anchor(xyz, p0, E):
    """GT frame-0 points p0 (M,3) + predicted motion, one depth scale for the camera -> world tracks (T,M,3)."""
    z_gt = (p0 @ E[:3, :3].T + E[:3, 3])[:, 2]
    s = z_gt.median() / xyz[0, :, 2].median().clamp_min(1e-6)
    return p0[None] + (s * (xyz - xyz[:1])) @ E[:3, :3]


@torch.no_grad()
def predict(model, c, seed):
    """World tracks (11,P,3) of the clip's scored object points: all views generated jointly, read out per view."""
    dev = model.device
    t = lambda a: torch.from_numpy(np.asarray(a)).to(dev)                     # noqa: E731
    V = len(c["serials"])
    z0 = torch.cat(list(t(c["z0"]).float()), -1)[None]                       # (1,32,16,V*16)
    hint = {"pts": t(c["gripper_pts"]).float()[None], "nrm": t(c["gripper_nrm"]).float()[None],
            "grip": t(c["grip"])[None], "K": t(c["K"])[None], "E": t(c["E"])[None]}
    z = model.generate(z0, hint, generator=torch.Generator(dev).manual_seed(seed))[0]   # (11,32,16,V*16)
    W = z.shape[-1] // V
    pred = torch.zeros(c["gt"].shape, device=dev)
    ends = np.cumsum(c["query_count"])
    for v in range(V):
        if c["query_count"][v] == 0:
            continue
        p0, K, E = t(c["query_pts"][ends[v] - c["query_count"][v]:ends[v]]), t(c["K"][v]), t(c["E"][v])
        uv = (project(p0, K, E) / 255.0).clamp(0, 1).float()
        world = anchor(track_frame0(model, z[..., v * W:(v + 1) * W], uv), p0, E)
        sel = t(c["obj_view"] == v)
        pred[:, sel] = world[:, t(c["obj_query"][c["obj_view"] == v]).long()]
    return pred


def score(pred, c):
    """Per-clip errors of the three groups: entries n, summed error, mean (m) and counts below each ACC threshold."""
    gt = torch.from_numpy(c["gt"]).to(pred.device).double()
    l2 = (pred.double() - gt).norm(dim=-1)
    m, mv = torch.from_numpy(c["scored"]).to(pred.device), torch.from_numpy(c["moving"]).to(pred.device)[None]
    masks = {"all": m, "static": m & ~mv, "moving": m & mv}
    row = {}
    for g in GROUPS:
        e = l2[masks[g]]
        row[g] = {"n": int(e.numel()), "sum": float(e.sum()), "mean": e.mean().item() if e.numel() else math.nan,
                  "acc": [int((e < a).sum()) for a in ACC]}
    return row


def aggregate(rows):
    """Mean over clips of the per-clip mean (clips with entries in the group), pooled mean and pooled accuracy."""
    tab = {}
    for g in GROUPS:
        rs = [r[g] for r in rows if r[g]["n"] > 0]
        n = sum(r["n"] for r in rs)
        tab[g] = {"per_clip_cm": float(np.mean([r["mean"] for r in rs])) * 100, "pooled_cm": sum(r["sum"] for r in rs) / n * 100,
                  "acc_pct": (np.sum([r["acc"] for r in rs], 0) / n * 100).tolist(), "clips": len(rs), "entries": n}
    return tab


def print_table(name, tab):
    print(f"{name}: per-clip mean 3D error (cm), mean over clips  |  share of entries below "
          + " / ".join(f"{a * 100:g}" for a in ACC) + " cm (%)")
    for g in GROUPS:
        e = tab[g]
        print(f"  {g:7s} {e['per_clip_cm']:6.3f}   |  " + " / ".join(f"{x:.1f}" for x in e["acc_pct"])
              + f"   ({e['clips']} clips, {e['entries']:,} entries, pooled {e['pooled_cm']:.3f} cm)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True, help="directory of the DROID eval pack (meta.json, clips_*.npz)")
    ap.add_argument("--ckpt", help="released DROID model directory (tokenizer.pt, dynamics.pt)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--static", action="store_true", help="no-motion baseline: every point stays at frame 0")
    ap.add_argument("--seed-offset", type=int, default=0, help="another sample per clip (0 = the paper's table)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="first N clips only (quick check)")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    model = None
    if not a.static:
        from phystate import PhyState
        model = PhyState.from_pretrained(a.ckpt, device=a.device, rgb_decoder=False)
    os.makedirs(a.out, exist_ok=True)
    rows, t0 = [], time.time()
    for i, c in enumerate(load_pack(a.pack)):
        if a.limit and i >= a.limit:
            break
        seed = int(c["seed"]) + 100000 * a.seed_offset
        if a.static:
            gt = torch.from_numpy(c["gt"]).double()
            pred = gt[:1].expand_as(gt)
        else:
            pred = predict(model, c, seed)
        rows.append({"key": c["key"], "views": len(c["serials"]), "seed": seed, **score(pred, c)})
        if (i + 1) % 100 == 0:
            print(f"[{i + 1} clips, {(time.time() - t0) / 60:.1f} min] all {aggregate(rows)['all']['per_clip_cm']:.3f} cm",
                  flush=True)
    tab = aggregate(rows)
    json.dump(rows, open(os.path.join(a.out, "per_clip.json"), "w"))
    json.dump({"model": "no motion" if a.static else "PhyState", "seed_offset": a.seed_offset, "table": tab},
              open(os.path.join(a.out, "table.json"), "w"), indent=1)
    print_table("No motion" if a.static else f"PhyState (seed offset {a.seed_offset})", tab)


if __name__ == "__main__":
    main()
