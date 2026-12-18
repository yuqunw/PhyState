"""Ground-truth object geometry from the GSO collision meshes in the evaluation pack (<pack>/gso/<asset_id>/): the
in-view test, and signed gaps of posed meshes to a plane or to each other. A mesh is represented by 4,000 surface
samples (seeded per asset) with a KD-tree; the inside/outside sign comes from ray casting on the mesh."""
import json
import os
import zlib
from functools import lru_cache

import numpy as np
import trimesh
from scipy.spatial import cKDTree

N_SAMPLES = 4000


@lru_cache(maxsize=256)
def asset_geometry(gso_dir, asset_id, scale):
    """(surface samples (N,3), KD-tree over them, trimesh mesh) of one object in its own frame. Kubric scales each GSO
    asset so that the longest side of its bounding box (data.json kwargs.bounds) equals the object's `scale`."""
    d = os.path.join(gso_dir, asset_id)
    mesh = trimesh.load(os.path.join(d, "collision_geometry.obj"), force="mesh")
    lo, hi = np.asarray(json.load(open(os.path.join(d, "data.json")))["kwargs"]["bounds"], np.float64)
    mesh.apply_scale(scale / float((hi - lo).max()))
    mesh.ray = trimesh.ray.ray_triangle.RayMeshIntersector(mesh)   # trimesh's own ray test (needs rtree), as in the paper,
    #                                                                 also when embree is installed (its float32 rays differ)
    pts, _ = trimesh.sample.sample_surface(mesh, N_SAMPLES, seed=zlib.crc32(asset_id.encode()))
    pts = np.asarray(pts, np.float64)
    return pts, cKDTree(pts), mesh


def in_view_fraction(pts, R, t, Kmat, Rwc):
    """Share of an object's surface samples (posed by R, t) in front of the camera and inside the image of one frame.
    Kubric intrinsics map camera coordinates to normalized [0, 1] image coordinates; Rwc = world-to-camera (4,4)."""
    c = (Rwc[:3, :3] @ (pts @ R.T + t).T).T + Rwc[:3, 3]
    uvw = (Kmat @ c.T).T
    front = uvw[:, 2] > 1e-6
    uv = np.full((len(c), 2), -9.0)
    uv[front] = uvw[front, :2] / uvw[front, 2:3]
    return float((front & (uv[:, 0] >= 0) & (uv[:, 0] <= 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= 1)).mean())


def plane_gap_series(geom, poses, plane):
    """Per frame, the lowest signed height of the posed surface samples above the plane (n, d); < 0 = below it.
    poses: list of (R, t), (None, None) where the object has no pose."""
    n, d = plane
    gap = np.full(len(poses), np.nan)
    for t, (R, tr) in enumerate(poses):
        if R is not None:
            gap[t] = float(((geom[0] @ R.T + tr) @ n - d).min())
    return gap


def _signed_gap(pts_local, d, geom, near=0.06):
    """Distances of points (in geom's frame) to geom's surface -> signed gap: minus the deepest inside point's distance
    if any point near the surface is inside the mesh, else the smallest distance."""
    g = float(d.min())
    cand = np.where(d < max(near, g + 0.01))[0]
    if len(cand):
        inside = geom[2].contains(pts_local[cand])
        if inside.any():
            return float(-(d[cand][inside].max()))
    return g


def pair_gap_series(geomA, geomB, posesA, posesB, skip_beyond=0.30):
    """Per frame, the signed gap between two posed meshes (> 0 apart, < 0 interpenetrating), the smaller of the two
    directions. Frames whose bounding-sphere lower bound exceeds 30 cm store that bound instead (far from contact)."""
    T = len(posesA)
    gap = np.full(T, np.nan)
    radA, radB = float(np.linalg.norm(geomA[0], axis=1).max()), float(np.linalg.norm(geomB[0], axis=1).max())
    todo = []
    for t in range(T):
        if posesA[t][0] is None or posesB[t][0] is None:
            continue
        lb = float(np.linalg.norm(np.asarray(posesA[t][1]) - np.asarray(posesB[t][1]))) - radA - radB
        if lb > skip_beyond:
            gap[t] = lb
        else:
            todo.append(t)
    for t in todo:
        (Ra, ta), (Rb, tb) = posesA[t], posesB[t]
        QA = (geomA[0] @ Ra.T + ta - tb) @ Rb                  # A's samples in B's frame
        QB = (geomB[0] @ Rb.T + tb - ta) @ Ra
        gap[t] = min(_signed_gap(QA, geomB[1].query(QA, k=1)[0], geomB),
                     _signed_gap(QB, geomA[1].query(QB, k=1)[0], geomA))
    return gap
