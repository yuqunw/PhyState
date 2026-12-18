#!/usr/bin/env python
"""One run's Kubric metrics over a scene set, from <run>/scores/<scene>.json (score.py) -> <run>/summary.json.
Per row (perc = tokenizer, gen_k = world-model sample k):
  apd      APD^s, mean over scenes of the per-scene value (scenes without a scored point are left out)
  dir      velocity direction error (degrees), mean over scenes of the per-scene mean
  acc      |a - g| (m/s^2), mean over scenes of the per-scene mean
  within1  share of objects whose predicted first-collision frame is within one frame of the GT frame (an object
           whose collision head never fires counts as predicted at frame 24), pooled over all scenes' objects
  rigid23  share of moving objects rigid at frame 23 (> 90 % of points within 10 % of object scale of the object's
           own frame-3 shape; no fit = not rigid), pooled
  merge    share of GT-colliding pairs that merge, pooled
    python kubric/eval/aggregate.py --run results/kubric --scenes kubric/eval/scenes.txt
"""
import argparse
import json
import os

import numpy as np

T = 24


def summarize(scores):
    """scores: per-scene dicts (score.py), in scene-list order -> {row: metrics}."""
    out = {}
    for row in sorted({r for sc in scores for r in sc["rows"]}):
        R = [sc["rows"][row] for sc in scores if row in sc["rows"]]
        mean = lambda k: float(np.mean([r[k] for r in R if r[k] is not None]))       # noqa: E731
        err = np.asarray([abs((T if t_hat is None else t_hat) - first) for r in R for _, t_hat, first in r["contact"]],
                         np.float64)
        rig = [share is not None and share > 0.9 for r in R for _, share in r["rigid23"]]
        merged = [m for r in R for _, _, m in r["merge"]]
        out[row] = dict(n_scenes=len(R), apd=mean("apd"), dir=mean("dir"), acc=mean("acc"),
                        within1=float((err <= 1).mean()), rigid23=float(np.mean(rig)),
                        merge=sum(merged) / max(len(merged), 1),
                        n_contact=len(err), n_rigid=len(rig), n_pairs=len(merged))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--scenes", required=True, help="scene list file; every scene must be scored")
    a = ap.parse_args()
    names = sorted(open(a.scenes).read().split())
    missing = [n for n in names if not os.path.exists(os.path.join(a.run, "scores", f"{n}.json"))]
    assert not missing, f"{len(missing)} scenes not scored, e.g. {missing[:3]}"
    S = summarize([json.load(open(os.path.join(a.run, "scores", f"{n}.json"))) for n in names])
    json.dump(dict(scenes=os.path.basename(a.scenes), n_scenes=len(names), rows=S),
              open(os.path.join(a.run, "summary.json"), "w"), indent=1)
    for row, E in S.items():
        print(f"{row:6s} APD {100 * E['apd']:.1f}  Dir {E['dir']:.1f}  |a-g| {E['acc']:.2f}  +-1 {100 * E['within1']:.1f}  "
              f"Rig23 {100 * E['rigid23']:.1f}  Merge {100 * E['merge']:.2f}")


if __name__ == "__main__":
    main()
