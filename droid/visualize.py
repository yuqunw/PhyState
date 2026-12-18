#!/usr/bin/env python
"""One DROID clip in 4D: the PointWorld ground truth next to PhyState's prediction, with the gripper points.

The robot model sees frame 0 of every camera and the gripper motion and generates frames 1-10 (as eval.py). Every
PointWorld track that is visible at frame 0 is followed by the 4D decoder and anchored at its frame-0 position (as
eval.py). The viewer also shows the decoded RGB of the generated frames. The default clip is "Cloth lifted" from the
paper's supplementary material.

    python droid/visualize.py --pack data/droid_eval --pointworld /data/PointWorld-DROID/droid --ckpt checkpoints/droid \
        --out droid_cloth.html
"""
import argparse
import io
import os
import sys

import h5py
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phystate import PhyState                                                      # noqa: E402
from phystate.viewer import Cloud, Overlay, jpeg, write_viewer                     # noqa: E402
from eval import anchor, load_pack, project, track_frame0                          # noqa: E402

CLOTH = "CLVR+236539bc+2023-06-25-18h-49m-29s-50:61"


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True, help="the evaluation pack built by prepare.py")
    ap.add_argument("--pointworld", required=True, help="restored PointWorld-DROID directory with flows-fs-optimized/")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--clip", default=CLOTH, help="clip key (see the pack's keys)")
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--out", required=True, help="output .html")
    a = ap.parse_args()
    c = next((c for c in load_pack(a.pack) if c["key"] == a.clip), None)
    assert c is not None, f"{a.clip} is not in {a.pack}"
    model = PhyState.from_pretrained(a.ckpt)
    dev = model.device
    t = lambda x: torch.from_numpy(np.asarray(x)).to(dev)                           # noqa: E731
    V = len(c["serials"])
    hint = {"pts": t(c["gripper_pts"]).float()[None], "nrm": t(c["gripper_nrm"]).float()[None],
            "grip": t(c["grip"])[None], "K": t(c["K"])[None], "E": t(c["E"])[None]}
    z0 = torch.cat(list(t(c["z0"]).float()), -1)[None]
    seed = int(c["seed"]) + 100000 * a.seed_offset
    z = model.generate(z0, hint, generator=torch.Generator(dev).manual_seed(seed))[0]      # (11,32,16,V*16)
    episode, clip = a.clip.rsplit("-", 1)
    gt, pred, rgb, real, decoded = [], [], [], [], []
    with h5py.File(os.path.join(a.pointworld, "flows-fs-optimized", f"{episode}_flows.h5"), "r") as h:
        for v, s in enumerate(c["serials"]):
            cam = h[clip][f"camera_{s}_ext"]
            idx = np.flatnonzero(cam["scene_visibility"][0] & cam["scene_depth_valid_mask"][0])
            flows = cam["scene_flows"][:, idx].astype(np.float32)                    # (11,N,3) world, metres
            p0, K, E = t(flows[0]), t(c["K"][v]), t(c["E"][v])
            zv = z[..., v * 16:(v + 1) * 16]
            pred.append(anchor(track_frame0(model, zv, (project(p0, K, E) / 255.0).clamp(0, 1).float()), p0, E).cpu().numpy())
            gt.append(flows)
            rgb.append(cam["scene_colors"][0, idx])
            o = c["rgb0_offsets"]
            frame0 = Image.open(io.BytesIO(c["rgb0_jpeg"][o[v]:o[v + 1]].tobytes())).convert("RGB")
            real.append(np.asarray(frame0.resize((456, 256), Image.BICUBIC)))       # back to 16:9 for display
            decoded.append([np.asarray(Image.fromarray(f).resize((456, 256), Image.BICUBIC)) for f in model.rgb(zv)])
    side = lambda frames: [jpeg(np.concatenate(f, 1)) for f in frames]               # noqa: E731  views side by side
    grip = Overlay("Gripper", c["gripper_pts"].astype(np.float32), color=(1.0, 0.3, 0.65), size=1.2)
    rgb = np.concatenate(rgb)
    clouds = [Cloud("Ground truth", np.concatenate(gt, 1), rgb, frames=side([real]), overlays=[grip]),
              Cloud("PhyState", np.concatenate(pred, 1), rgb, frames=side(list(zip(*decoded))), overlays=[grip])]
    E0 = c["E"][0].astype(np.float64)
    tg = c["gt"][0].mean(0)                                   # start view: from the first camera toward the object points
    eye = tg + 1.35 * (-E0[:3, :3].T @ E0[:3, 3] - tg)
    write_viewer(a.out, f"DROID {a.clip}: frame 0 observed, frames 1-10 generated", clouds, observed=1, eye=eye,
                 target=tg, fps=3)
    print(f"wrote {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
