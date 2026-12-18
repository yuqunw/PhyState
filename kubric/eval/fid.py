#!/usr/bin/env python
"""FID_23 of one run: frame 23 (the last predicted frame) of every scene's decoded RGB (<run>/rgb/<scene>.npz,
infer.py --rgb) against GT frame 23 of the same scenes, one frame per scene. Features: Inception-v3 pool features
(torch-fidelity "inception-v3-compat", 2048-d) of the 256x256 frames. Rows: recon (tokenizer) and gen_k.
As in the paper, FID is computed on each block of 500 consecutive scenes of the list and averaged over the blocks
(scenes.txt = three blocks of 500); FID is biased upward for small sets, so this differs from one FID over all scenes.
    python kubric/eval/fid.py --pack data/kubric_eval --run results/kubric --scenes kubric/eval/scenes.txt
Writes <run>/fid23.json {row: FID}. Runs on the GPU if there is one, else on the CPU (about 15 minutes for 1,500 scenes).
"""
import argparse
import json
import os

import numpy as np
import scipy.linalg
import torch
from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3

FRAME = 23
BLOCK = 500


@torch.no_grad()
def inception(fe, frames, device, batch=32):
    """(N,H,W,3) uint8 -> (N,2048) features."""
    x = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2)
    return np.concatenate([fe(x[i:i + batch].to(device))[0].float().cpu().numpy() for i in range(0, len(x), batch)])


def frechet(f1, f2):
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    covmean = scipy.linalg.sqrtm(s1 @ s2)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean.real))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--run", required=True, help="directory with rgb/ (infer.py --rgb)")
    ap.add_argument("--scenes", required=True, help="scene list file")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    names = open(a.scenes).read().split()                     # file order: blocks of BLOCK scenes
    gt = np.stack([np.load(os.path.join(a.pack, "scenes", f"{n}.npz"))["video"][FRAME].transpose(1, 2, 0) for n in names])
    rgb = [np.load(os.path.join(a.run, "rgb", f"{n}.npz")) for n in names]
    rows = [r for r in rgb[0].files if all(r in z.files for z in rgb)]
    fe = FeatureExtractorInceptionV3("inception-v3-compat", ["2048"]).to(a.device).eval()
    g = inception(fe, gt, a.device)
    blocks = [slice(i, i + BLOCK) for i in range(0, len(names), BLOCK)]
    out = {}
    for r in sorted(rows):
        f = inception(fe, np.stack([z[r][FRAME] for z in rgb]), a.device)
        out[r] = float(np.mean([frechet(f[b], g[b]) for b in blocks]))
    json.dump(dict(scenes=os.path.basename(a.scenes), n_scenes=len(names), fid23=out),
              open(os.path.join(a.run, "fid23.json"), "w"), indent=1)
    print({r: round(v, 2) for r, v in out.items()})


if __name__ == "__main__":
    main()
