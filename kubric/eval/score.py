#!/usr/bin/env python
"""Per-scene Kubric metrics of every predicted row (perc = tokenizer, gen_k = world-model sample k), CPU.
Reads <run>/pred/<scene>.npz (infer.py) and the evaluation pack; writes <run>/scores/<scene>.json.

Scored objects ("kept"): >= 50 % of their best visible pixel count visible in the query frame (frame 3). Each row is
first re-solved onto its own camera (geometry.camera_fix: rigid fit of its floor points onto its frame-3 floor
points), and every object gets a rigid pose per frame (geometry.fit_objects). Per scene and row:
  apd     APD^s: kept moving objects (> 0.25 m/s at frame 3, no contact at frame 3), GT-visible points, frames 4 up to
          and including the object's first collision frame; one scale per object along the camera rays fitted at
          frame 3 (score.ray_errors). Mean over the thresholds 5/10/20/40/80 cm of the share of points within it.
  dir     velocity direction: mean angle (degrees) between predicted and GT point velocity; "physics" objects (kept,
          moving, >= 80 % in view in an observed frame), in-view frames 4.. up to min(GT first collision, the row's
          own first predicted collision, score.window_end); GT-visible points with GT speed > 0.25 m/s and predicted
          speed > 0.05 m/s.
  acc     |a - g|: per physics object, the mean predicted velocity of its points, central difference over frames
          t-1, t+1 (12 fps) against gravity (0, 0, -10) m/s^2; stencils whose three frames are in view, contact-free
          and before the GT first collision, and t + 1 <= the row's window end. Mean over the scene's stencils.
  contact first-collision frame of physics objects with a GT first collision >= 4 in view: [obj, predicted, GT]; the
          predicted frame is the first frame >= 4, in view, where the mean collision probability of the object's
          points is >= 0.5 (None: never).
  rigid23 kept movers: [obj, share of points within 10 % of object scale of the object's own frame-3 shape after a
          rigid fit at frame 23] (None: no fit).
  merge   object pairs with a GT collision at a frame >= 4 (both kept): [a, b, merged], merged = an object goes into the
          other after a predicted collision (score.merge_pair).
    python kubric/eval/score.py --pack data/kubric_eval --run results/kubric --scenes kubric/eval/scenes.txt
"""
import argparse
import json
import os
import warnings
from multiprocessing import Pool

import numpy as np

from geometry import camera_fix, fit_objects, fit_plane, hull_depth, point_hull, solve_pose
from meshes import asset_geometry, pair_gap_series, plane_gap_series
from scene import K, MOVER_SPEED, T, VIS_MIN, pre_window, scene_setup

DT = 1.0 / 12.0
GRAVITY = np.array([0.0, 0.0, -10.0])         # Kubric gravity, m/s^2
APD_THRESH = (0.05, 0.10, 0.20, 0.40, 0.80)   # m
MIN_PRED_SPEED = 0.05                         # m/s: slower predicted points have no direction
COLL_PROB = 0.5                               # collision head threshold (object = mean over its points)
REACH = 0.05                                  # m: mesh gap of a contact
V_MIN = 0.5                                   # m/s: closing speed of a collision
PAIR_MARGIN = 0.3                             # m: pairs farther apart (centres beyond both radii + this) never collide
RIGID_TOL = 0.10                              # rigidity: residual / object scale
DEPTH_MIN, DEPTH_FRAMES, SEEN_MIN = 0.30, 6, 0.2   # merge: penetration depth ratio, frames, predicted-visible share


def angle_deg(u, v):
    nu, nv = np.linalg.norm(u, axis=-1), np.linalg.norm(v, axis=-1)
    c = (u * v).sum(-1) / np.maximum(nu * nv, 1e-12)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def ray_errors(P, gt_pos, gv, Rcw, ps, m, win):
    """3D errors of one object (points m) at its GT-visible points of the frames in win, after one scale along the
    camera rays: in the row's (re-solved) camera frames, s = argmin |s p - g|^2 over the object's GT-visible points of
    frame K-1 (1 if none or s <= 0), and the prediction becomes s p - (s - 1) g tau^2 / 2 (tau = time since K-1), so
    that gravity, which does not scale with depth, keeps its metric size."""
    Rm = np.repeat(np.eye(3)[None], T, 0) if ps is None else ps[:, :, :3]
    tr = np.zeros((T, 3)) if ps is None else ps[:, :, 3]
    c = np.einsum("tij,tj->ti", Rm, Rcw[:, :3, 3]) + tr
    Rc = np.einsum("tij,tjk->tik", Rm, Rcw[:, :3, :3])
    Po = np.einsum("tji,tmj->tmi", Rc, P[:, m] - c[:, None])
    Go = np.einsum("tji,tmj->tmi", Rc, gt_pos[:, m] - c[:, None])
    Vo = gv[:, m]
    k1 = np.zeros(T, bool)
    k1[K - 1] = True
    p, g = Po[k1[:, None] & Vo], Go[k1[:, None] & Vo]
    s = float((p * g).sum() / max((p * p).sum(), 1e-12)) if len(p) else 1.0
    s = s if s > 0 else 1.0
    tau2 = ((np.arange(T) - (K - 1)) * DT) ** 2
    Q = Po * s - (s - 1) * 0.5 * tau2[:, None, None] * np.einsum("tji,j->ti", Rc, GRAVITY)[:, None]
    return np.linalg.norm(Q - Go, axis=-1)[win[:, None] & Vo]


def closing(ka, kb):
    """Closing speeds (+ = approaching) of two objects per frame: from the velocity head (relative velocity along the
    centre line) and from the fitted poses (decrease of the centre distance, backward difference)."""
    d = kb["cen"] - ka["cen"]
    dist = np.linalg.norm(d, axis=1)
    u = d / np.maximum(dist, 1e-9)[:, None]
    head = -(u * (kb["vel"] - ka["vel"])).sum(1)
    pose = np.full(len(dist), np.nan)
    pose[1:] = -(dist[1:] - dist[:-1]) / DT
    return head, pose


def onsets(gap, head, pose):
    """Predicted contact onsets in one gap series (object-floor or object-object) -> [(j, collide)], impact in [j, j+1):
      reach  the gap drops from > 5 cm to <= 5 cm at frame t (j = t-1); collide = both closing speeds >= 0.5 m/s
             (velocity head over t-2..t-1, poses over t-1..t)
      swept  the gap is > 5 cm at t, but closing at >= 0.5 m/s (velocity head and the gap's own shrink rate) brings it
             to <= 5 cm within one frame (j = t, always a collision): fast impacts that no frame shows in contact;
             only the first frame of a run."""
    out, last = [], None
    gr = np.full(T, np.nan)
    gr[1:] = -(gap[1:] - gap[:-1]) / DT
    for t in range(max(K - 1, 2), T):
        if not (np.isfinite(gap[t]) and np.isfinite(gap[t - 1])):
            continue
        if gap[t] <= REACH < gap[t - 1]:
            vh, vp = float(np.nanmean(head[t - 2:t])), float(np.nanmean(pose[t - 1:t + 1]))
            out.append((t - 1, bool(vh >= V_MIN and vp >= V_MIN)))
        elif (gap[t] > REACH and head[t] >= V_MIN and gr[t] >= V_MIN and gap[t] - min(head[t], gr[t]) * DT <= REACH
              and last != t - 1):
            out.append((t, True))
            last = t
    return out


def merge_pair(gap, depth, head, pose, seen):
    """A pair merges when, after a predicted collision, one object goes into the other instead of bouncing off. Contact
    onsets: the mesh gap drops from > 5 cm to <= 5 cm at tc (tc >= K-1); collision = both closing speeds >= 0.5 m/s.
    Until the pair separates again (gap > 5 cm), count runs of frames >= K whose penetration depth of the two predicted
    point hulls is >= 30 % (geometry.hull_depth). Merged if the first collision with a run of >= 6 frames has both
    objects >= 20 % predicted visible at tc+1 (seen(tc)), or if any collision's run is still going at the last frame
    (cut by the end of the video) with both objects seen."""
    events = []
    for tc in range(max(K - 1, 2), T):
        if not (np.isfinite(gap[tc]) and gap[tc] <= REACH and np.isfinite(gap[tc - 1]) and gap[tc - 1] > REACH):
            continue
        vh, vp = float(np.nanmean(head[tc - 2:tc])), float(np.nanmean(pose[tc - 1:tc + 1]))
        best = run = 0
        cut = False
        for t in range(tc, T):
            if not (np.isfinite(gap[t]) and gap[t] <= REACH):
                cut = True
                break
            if t >= K and np.isfinite(depth[t]) and depth[t] >= DEPTH_MIN:
                run += 1
                best = max(best, run)
            else:
                run = 0
        events.append((tc, bool(vh >= V_MIN and vp >= V_MIN), best, 0 if cut else run))
    first = next((e for e in events if e[1] and e[2] >= DEPTH_FRAMES), None)
    return bool((first is not None and seen(first[0]) >= SEEN_MIN)
                or any(collide and end_run >= 1 and seen(tc) >= SEEN_MIN for tc, collide, _, end_run in events))


def score_row(s, pred, row, geoms):
    """All metrics of one row of one scene."""
    obj_of, nobj, t0, ob_ = s["obj_of"], len(s["obj_of"]), s["t0"], s["objects"]
    objs = sorted(ob_)
    kept = sorted(o for o in objs if ob_[o]["vis_share"] >= VIS_MIN)
    phys = [o for o in kept if ob_[o]["physics"]]
    pos, vel, vis, coll = (pred[f"{row}__{k}"].astype(np.float64) for k in ("pos", "vel", "vis", "coll"))
    P, Vh, G, ps = camera_fix(pos[:, :nobj], vel[:, :nobj], pos[:, nobj:], K)
    vis, coll = vis[:, :nobj], coll[:, :nobj]
    fits = fit_objects(s, P, vis)
    poses = {o: [(fits[o]["R"][t], fits[o]["t"][t]) if fits[o]["ok"][t] else (None, None) for t in range(T)] for o in objs}
    cen = {o: ob_[o]["template"].mean(0) for o in objs}            # centre of the query points, object frame
    kin = {o: dict(cen=np.array([fits[o]["R"][t] @ cen[o] + fits[o]["t"][t] if fits[o]["ok"][t] else np.full(3, np.nan)
                                 for t in range(T)]),
                   vel=Vh[:, obj_of == o].mean(1)) for o in objs}  # fitted centre, mean velocity-head output
    out = {}

    # ---- APD^s
    movers = [o for o in kept if ob_[o]["moving"]]
    if movers:
        ray = []
        for o in movers:
            ray += ray_errors(P, s["gt_pos"], s["gt_vis"] > 0.5, s["Rcw"], ps, obj_of == o, pre_window(ob_[o])).tolist()
        ray = np.asarray(ray, np.float64)
        out["apd"] = float(np.mean([(ray < th).mean() for th in APD_THRESH])) if len(ray) else None
    else:
        out["apd"] = None

    # ---- first predicted collision of each physics object: collision head, or a colliding onset against the row's
    # own floor plane (one plane per clip through its re-solved floor points) or another object
    t_hat = {}
    for o in phys:
        prob = coll[:, obj_of == o].mean(1)
        fires = np.where((prob >= COLL_PROB) & (np.arange(T) >= K) & ob_[o]["in_view"])[0]
        t_hat[o] = int(fires[0]) if len(fires) else None
    n, d = fit_plane(G.reshape(-1, 3))
    ev = {o: [] for o in phys}
    for o in phys:
        gap = plane_gap_series(geoms[o], poses[o], (n, d))
        h = kin[o]["cen"] @ n - d
        pose = np.full(T, np.nan)
        pose[1:] = -(h[1:] - h[:-1]) / DT
        ev[o] += onsets(gap, -(kin[o]["vel"] @ n), pose)
    gaps = {}

    def pair_gap(a, b):
        if (a, b) not in gaps:
            gaps[(a, b)] = pair_gap_series(geoms[a], geoms[b], poses[a], poses[b])
        return gaps[(a, b)]
    rad = {o: float(np.linalg.norm(geoms[o][0], axis=1).max()) for o in objs}
    for i, a in enumerate(objs):
        for b in objs[i + 1:]:
            if a not in ev and b not in ev:
                continue
            dd = np.linalg.norm(kin[a]["cen"] - kin[b]["cen"], axis=1)
            if not (np.nan_to_num(dd[K - 2:], nan=1e3) < rad[a] + rad[b] + PAIR_MARGIN).any():
                continue
            for e in onsets(pair_gap(a, b), *closing(kin[a], kin[b])):
                for o in (a, b):
                    if o in ev:
                        ev[o].append(e)
    end = {}
    for o in phys:
        js = [j for j, collide in ev[o] if collide and j >= K]
        cand = [x for x in (t_hat[o], min(js) if js else None) if x is not None]
        end[o] = T - 1 if not cand else min(T - 1, min(cand))

    # ---- velocity direction and |a - g| up to the window end
    ang_all, acc = [], []
    for o in phys:
        ob, m = ob_[o], obj_of == o
        pre = pre_window(ob)
        gv = s["gt_vis"][:, m] > 0.5
        sp_g, sp_p = np.linalg.norm(s["gt_vel"][:, m], axis=-1), np.linalg.norm(Vh[:, m], axis=-1)
        ang = angle_deg(Vh[:, m], s["gt_vel"][:, m])
        for t in range(K, T):
            if ob["in_view"][t] and pre[t] and t <= end[o]:
                mv = gv[t]
                ang_all += ang[t][mv][(sp_g[t][mv] > MOVER_SPEED) & (sp_p[t][mv] > MIN_PRED_SPEED)].tolist()
        fr = pre & ~ob["contact"] & ob["in_view"]
        for t in range(K + 1, T - 1):
            if fr[t - 1] and fr[t] and fr[t + 1] and t + 1 <= end[o]:
                a_v = (Vh[t + 1, m].mean(0) - Vh[t - 1, m].mean(0)) / (2 * DT)
                acc.append(float(np.linalg.norm(a_v - GRAVITY)))
    out["dir"] = float(np.mean(np.asarray(ang_all, np.float64))) if ang_all else None
    out["acc"] = float(np.mean(np.asarray(acc, np.float64))) if acc else None

    # ---- first-collision frame
    out["contact"] = [[o, t_hat[o], ob_[o]["first"]] for o in phys
                      if ob_[o]["first"] is not None and ob_[o]["in_view"][ob_[o]["first"]]]

    # ---- rigidity at the last frame
    out["rigid23"] = []
    for o in kept:
        if not ob_[o]["mover"]:
            continue
        m = obj_of == o
        X, Y, share = P[K - 1, m], P[T - 1, m], None
        if np.isfinite(X).all() and np.isfinite(Y).all():
            f = solve_pose(X, Y, vis[T - 1, m] * vis[K - 1, m])
            if f is not None:
                r = f[2] / ob_[o]["scale"]
                share = float(np.mean(r[np.isfinite(r)] <= RIGID_TOL))
        out["rigid23"].append([o, share])

    # ---- merges of GT-colliding pairs
    hulls, out["merge"] = {}, []
    for a, b in s["gt_pairs"]:
        for o in (a, b):
            if o not in hulls:
                hulls[o] = point_hull(P[t0, obj_of == o], fits[o], t0)
        gap = pair_gap(a, b)
        hs, hb = (a, b) if (hulls[a] or {"vol": 0})["vol"] <= (hulls[b] or {"vol": 0})["vol"] else (b, a)
        depth = np.full(T, np.nan)
        if hulls[a] is not None and hulls[b] is not None:
            for t in range(K, T):
                depth[t] = hull_depth(hulls[hs], fits[hs], hulls[hb], fits[hb], t)
        depth[~(np.isfinite(gap) & (gap <= REACH))] = np.nan
        seen = lambda tc: min(float((vis[min(T - 1, tc + 1), obj_of == o] > 0.5).mean()) for o in (a, b))  # noqa: E731
        out["merge"].append([a, b, merge_pair(gap, depth, *closing(kin[a], kin[b]), seen)])
    return out


def score_scene(job):
    pack, run, name = job
    warnings.simplefilter("ignore", RuntimeWarning)          # nanmean of all-NaN slices -> NaN, as intended
    np.random.seed(int(name))   # trimesh's inside test re-casts ambiguous rays in a random direction (global RNG)
    pred = np.load(os.path.join(run, "pred", f"{name}.npz"))
    s = scene_setup(pack, name)
    assert (s["sel"] == pred["sel"]).all() and (s["gsel"] == pred["gsel"]).all(), f"{name}: query points differ"
    assert int(pred["K"]) == K
    kept = {o for o, ob in s["objects"].items() if ob["vis_share"] >= VIS_MIN}
    s["gt_pairs"] = sorted({(int(a), int(b)) for j, a, b in s["sc"]["pair_events"] if j >= K and a in kept and b in kept})
    geoms = {o: asset_geometry(s["gso"], ob["asset"], ob["scale"]) for o, ob in s["objects"].items()}
    rows = [r for r in json.loads(str(pred["rows"])) if r == "perc" or r.startswith("gen_")]
    res = dict(scene=name, rows={r: score_row(s, pred, r, geoms) for r in rows})
    path = os.path.join(run, "scores", f"{name}.json")
    with open(path + ".tmp", "w") as f:                       # written whole, then renamed: an interrupted run resumes
        json.dump(res, f)
    os.replace(path + ".tmp", path)
    return name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--run", required=True, help="directory with pred/ (infer.py)")
    ap.add_argument("--scenes", required=True, help="scene list file")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--force", action="store_true", help="re-score scenes that already have a score file")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.run, "scores"), exist_ok=True)
    names = [n for n in open(a.scenes).read().split()
             if a.force or not os.path.exists(os.path.join(a.run, "scores", f"{n}.json"))]
    with Pool(a.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(score_scene, [(a.pack, a.run, n) for n in names])):
            if (i + 1) % 50 == 0 or i + 1 == len(names):
                print(f"  scored {i + 1}/{len(names)}", flush=True)


if __name__ == "__main__":
    main()
