"""One scene of the Kubric evaluation pack: loading, the fixed query points, and the ground-truth objects, cohorts and
windows the metrics use. Everything here is ground truth and independent of the model being evaluated."""
import os

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter

from geometry import quat_to_R
from meshes import asset_geometry, in_view_fraction

FORMAT = "phystate-kubric-eval-v1"
T, K = 24, 4                # base frames (12 fps), observed frames
QUERY_FRAME = K - 1         # query points are picked in the last observed frame
MIN_PTS, MAX_PTS = 8, 48    # query points per object: objects with fewer candidates are skipped, at most 48 are drawn
FLOOR_PTS = 128             # floor query points (camera re-solve and floor plane of each prediction)
MOVER_SPEED = 0.25          # m/s at the query frame
IN_VIEW = 0.8               # share of an object's surface inside the image for the object to count as in view
VIS_MIN = 0.5               # scored objects: visible pixels at the query frame >= 50 % of their best frame in the clip


def load_scene(pack, name):
    z = np.load(os.path.join(pack, "scenes", f"{name}.npz"))
    assert str(z["format"]) == FORMAT, f"{name}: not a {FORMAT} scene"
    return {k: z[k] for k in z.files}


def query_points(sc, name):
    """The fixed query points of a scene, identical for every model. Per object (ascending id), up to 48 points of the
    scene's tracks that are visible at the query frame and lie inside the object's segmentation mask eroded by 1 px
    (no label edge in their 3x3 neighbourhood); objects with fewer than 8 such points are not scored. Then up to 128
    floor points visible at the query frame that stay on the floor (|z| < 2 cm) through the observed frames. Drawn
    with numpy's default_rng(int(scene id)).
    -> sel (object points, indices into the scene's tracks), obj_of (their object), gsel (floor points); None if the
    scene has no object to score."""
    inst, visible = sc["instance_id"], ~sc["occluded"][:, QUERY_FRAME]
    seg = sc["segmentation"]
    interior = maximum_filter(seg, size=3, mode="nearest") == minimum_filter(seg, size=3, mode="nearest")
    rng = np.random.default_rng(int(name))
    sel, obj_of = [], []
    for o in np.unique(inst[inst >= 0]):
        if o >= len(sc["obj_asset"]):
            continue
        cand = np.where((inst == o) & visible)[0]
        ij = np.clip(np.floor(sc["coords"][cand, QUERY_FRAME]).astype(int), 0, interior.shape[0] - 1)
        cand = cand[interior[ij[:, 1], ij[:, 0]]]
        if len(cand) < MIN_PTS:
            continue
        take = rng.choice(cand, min(len(cand), MAX_PTS), replace=False)
        sel.append(take)
        obj_of.append(np.full(len(take), o))
    if not sel:
        return None
    on_floor = np.abs(sc["traj_3d"].astype(np.float64)[:, :K, 2]).max(1) < 0.02
    gsel = np.where((inst < 0) & visible & on_floor)[0]
    if len(gsel) > FLOOR_PTS:
        gsel = rng.choice(gsel, FLOOR_PTS, replace=False)
    return np.concatenate(sel), np.concatenate(obj_of), gsel


def scene_setup(pack, name):
    """Scene + query points + per scored object its ground truth:
      template     its query points at the query frame, in the object's own frame (rigid fits move this template)
      R, t         object pose per frame; scale, asset
      vis_share    visible pixels at the query frame / its maximum over the clip
      mover        speed > 0.25 m/s at the query frame; moving = mover and not in contact at the query frame
      physics      moving and >= 80 % in view in at least one observed frame
      in_view      (T,) >= 80 % of its surface inside the image
      first        first frame >= K with a collision label (impact in [first, first + 1)), or None
      contact      (T,) any contact force in [t, t + 1)
    None if the scene has no object to score."""
    sc = load_scene(pack, name)
    q = query_points(sc, name)
    if q is None:
        return None
    sel, obj_of, gsel = q
    gso = os.path.join(pack, "gso")
    Rwc = np.linalg.inv(sc["matrix_world"].astype(np.float64))
    inst = sc["instance_id"]
    objects = {}
    for o in np.unique(obj_of):
        o = int(o)
        R = np.stack([quat_to_R(x) for x in sc["obj_quat"][o]])
        t = sc["obj_pos"][o]
        scale, asset = float(sc["obj_scale"][o]), str(sc["obj_asset"][o])
        pts = asset_geometry(gso, asset, scale)[0]
        in_view = np.array([in_view_fraction(pts, R[j], t[j], sc["intrinsics"], Rwc[j]) for j in range(T)])
        label = sc["collision"][inst == o].any(axis=0)
        fut = np.flatnonzero(label[K:]) + K
        speed0 = float(np.linalg.norm(sc["obj_vel"][o, QUERY_FRAME]))
        moving = bool(speed0 > MOVER_SPEED and not sc["contact"][o, QUERY_FRAME])
        px = sc["obj_vis"][o]
        objects[o] = dict(
            template=(sc["traj_3d"][sel[obj_of == o], QUERY_FRAME].astype(np.float64) - t[QUERY_FRAME]) @ R[QUERY_FRAME],
            R=R, t=t, scale=scale, asset=asset, vis_share=float(px[QUERY_FRAME] / max(px.max(), 1.0)),
            mover=speed0 > MOVER_SPEED, moving=moving, physics=moving and in_view[:K].max() >= IN_VIEW,
            in_view=in_view >= IN_VIEW, first=int(fut[0]) if len(fut) else None, contact=sc["contact"][o])
    traj = sc["traj_3d"].astype(np.float64)
    return dict(name=name, sc=sc, T=T, K=K, t0=QUERY_FRAME, sel=sel, obj_of=obj_of, gsel=gsel, objects=objects, gso=gso,
                Rcw=sc["matrix_world"].astype(np.float64),
                gt_pos=sc["traj_3d"][sel].astype(np.float64).transpose(1, 0, 2),          # (T,M,3) world
                gt_vel=sc["velocity"][sel].astype(np.float64).transpose(1, 0, 2),
                gt_vis=(~sc["occluded"][sel]).T.astype(np.float64),                       # (T,M) 1 = visible
                gt_floor=traj[gsel].transpose(1, 0, 2))


def pre_window(ob):
    """(T,) frames K.. up to and including the object's first collision frame (all frames >= K without one)."""
    t = np.arange(T)
    return (t >= K) & (t <= ob["first"]) if ob["first"] is not None else t >= K
