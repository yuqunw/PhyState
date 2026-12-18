"""Rigid geometry of the Kubric metrics: rigid fits of predicted points, the camera re-solve on the predicted floor
points, floor planes, and the penetration depth of two convex hulls. All in Kubric world coordinates (z up, metres)."""
import numpy as np
from scipy.spatial import ConvexHull, cKDTree

THICK_MIN = 0.03            # merge depth: the hull extent the penetration depth is divided by is at least 3 cm


def quat_to_R(q):
    """Kubric quaternion (w, x, y, z) -> 3x3 rotation."""
    w, x, y, z = np.asarray(q, np.float64)
    n = w * w + x * x + y * y + z * z
    s = 0.0 if n < 1e-12 else 2.0 / n
    wx, wy, wz = s * w * x, s * w * y, s * w * z
    xx, xy, xz = s * x * x, s * x * y, s * x * z
    yy, yz, zz = s * y * y, s * y * z, s * z * z
    return np.array([[1 - (yy + zz), xy - wz, xz + wy],
                     [xy + wz, 1 - (xx + zz), yz - wx],
                     [xz - wy, yz + wx, 1 - (xx + yy)]])


def kabsch(X, Y):
    """R, t minimising |R X + t - Y| over rows."""
    mx, my = X.mean(0), Y.mean(0)
    U, _, Vt = np.linalg.svd((X - mx).T @ (Y - my))
    R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    return R, my - R @ mx


def camera_fix(pos, vel, floor, K):
    """Camera re-solve of one predicted row: per frame, the trimmed rigid fit of the row's own floor points onto its own
    floor points of the query frame K-1 (5 refits keeping residuals <= max(3 x median, 2 cm); identity with fewer than
    16 points), applied to every point of that frame; velocities are rotated. pos, vel (T,M,3), floor (T,G,3)
    -> (pos, vel, floor, (T,3,4) corrections or None)."""
    T = len(pos)
    if floor.shape[1] < 16:
        return pos, vel, floor, None
    ps = np.tile(np.c_[np.eye(3), np.zeros(3)], (T, 1, 1))
    for t in range(T):
        X, Y = floor[t], floor[K - 1]
        ok = np.isfinite(X).all(1) & np.isfinite(Y).all(1)
        X, Y = X[ok], Y[ok]
        if len(X) < 16:
            continue
        R, tr = kabsch(X, Y)
        for _ in range(5):
            res = np.linalg.norm(X @ R.T + tr - Y, axis=1)
            k = res <= max(3 * np.median(res), 0.02)
            if k.sum() < 16:
                break
            R, tr = kabsch(X[k], Y[k])
        ps[t] = np.c_[R, tr]
    Rm, tr = ps[:, :, :3], ps[:, :, 3]
    move = lambda X: np.einsum("tij,tmj->tmi", Rm, X) + tr[:, None]          # noqa: E731
    return move(pos), np.einsum("tij,tmj->tmi", Rm, vel), move(floor), ps


def _weighted_kabsch(X, P, w):
    w = w / max(w.sum(), 1e-12)
    mx, mp = (w[:, None] * X).sum(0), (w[:, None] * P).sum(0)
    Xc, Pc = X - mx, P - mp
    H = (w[:, None] * Pc).T @ Xc
    U, S, Vt = np.linalg.svd(H)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    return R, mp - R @ mx


def solve_pose(X, P, w0, huber=0.05, iters=4, min_pts=8):
    """Rigid pose of a template X (M,3) onto points P (M,3): weighted Kabsch with Huber reweighting (4 iterations,
    Huber 5 cm). w0 (M,) = initial weights (predicted visibility); points with zero weight are dropped.
    -> (R, t, residuals (M,), NaN for dropped points), or None with fewer than 8 points."""
    res = np.full(len(X), np.nan)
    w0 = np.asarray(w0, np.float64)
    keep = w0 > 1e-6
    if keep.sum() < min_pts:
        return None
    X, P, w = X[keep], P[keep], w0[keep].copy()
    for _ in range(iters):
        R, t = _weighted_kabsch(X, P, w)
        r = np.linalg.norm(P - (X @ R.T + t), axis=1)
        w = w0[keep] * np.where(r <= huber, 1.0, huber / np.maximum(r, 1e-12))
    res[keep] = np.linalg.norm(P - (X @ R.T + t), axis=1)
    return R, t, res


def fit_objects(s, pos, vis):
    """Per object and frame, the pose of its ground-truth template (query points at the query frame, in the object's
    frame) that best explains the predicted points, weighted by predicted visibility.
    -> {obj: dict(R=list of (3,3) or None, t (T,3) NaN where unsolved, ok (T,) bool)}."""
    fits = {}
    for o, ob in s["objects"].items():
        m = s["obj_of"] == o
        R, tr, ok = [None] * s["T"], np.full((s["T"], 3), np.nan), np.zeros(s["T"], bool)
        for t in range(s["T"]):
            P = pos[t, m].astype(np.float64)
            if not np.isfinite(P).all():
                continue
            f = solve_pose(ob["template"], P, vis[t, m].astype(np.float64))
            if f is not None:
                R[t], tr[t], ok[t] = f[0], f[1], True
        fits[o] = dict(R=R, t=tr, ok=ok)
    return fits


def fit_plane(pts, up=np.array([0.0, 0.0, 1.0]), min_pts=16):
    """Robust total-least-squares plane (3 refits keeping residuals <= max(3 x median, 1 mm)).
    -> (unit normal oriented up, offset d), signed height of x = n.x - d; None with fewer than 16 points."""
    p = np.asarray(pts, np.float64)
    p = p[np.isfinite(p).all(1)]
    if len(p) < min_pts:
        return None
    n = up
    d = 0.0
    for _ in range(3):
        c = p.mean(0)
        _, _, vt = np.linalg.svd(p - c, full_matrices=False)
        n = vt[-1]
        if n @ up < 0:
            n = -n
        d = float(n @ c)
        r = np.abs(p @ n - d)
        keep = r <= max(3.0 * np.median(r), 1e-3)
        if keep.sum() < min_pts:
            break
        p = p[keep]
    return n, d


def _outlier_mask(P, k=4, factor=3.0):
    """Drop stray points: mean distance to the 4 nearest neighbours above 3 x its median."""
    if len(P) < 8:
        return np.ones(len(P), bool)
    d, _ = cKDTree(P).query(P, k + 1)
    m = d[:, 1:].mean(1)
    return m <= factor * np.median(m)


def point_hull(P, fit, t0):
    """Convex hull of one object's predicted points of the query frame t0 (stray points removed), in the object frame of
    its fitted pose at t0: dict(eq = face planes, V = vertices, E = unit edge directions, vol), or None if the fit
    failed or the hull is degenerate."""
    P = P[np.isfinite(P).all(1)]
    P = P[_outlier_mask(P)]
    if not fit["ok"][t0] or len(P) < 4:
        return None
    X = (P - fit["t"][t0]) @ fit["R"][t0]
    try:
        h = ConvexHull(X)
    except Exception:
        return None
    if h.volume < 1e-9:
        return None
    E = np.unique(np.sort(np.concatenate([h.simplices[:, [0, 1]], h.simplices[:, [1, 2]], h.simplices[:, [0, 2]]]), 1),
                  axis=0)
    E = X[E[:, 1]] - X[E[:, 0]]
    return dict(eq=h.equations, V=X[h.vertices], E=E / np.linalg.norm(E, axis=1, keepdims=True), vol=float(h.volume))


def hull_depth(hs, fs, hb, fb, t):
    """Penetration depth of two convex hulls posed by their fits at frame t, as a fraction of hull hs's extent along the
    push-out axis (floored at 3 cm). The depth is the smallest projection overlap over the separating-axis candidates
    (face normals of both hulls, cross products of edge pairs): the exact minimum translation distance of two convex
    polytopes. 0 if the hulls are apart, NaN if a fit failed."""
    if not (fs["ok"][t] and fb["ok"][t]):
        return np.nan
    Va, Vb = hs["V"] @ fs["R"][t].T + fs["t"][t], hb["V"] @ fb["R"][t].T + fb["t"][t]
    Ea, Eb = hs["E"] @ fs["R"][t].T, hb["E"] @ fb["R"][t].T
    X = np.cross(Ea[:, None], Eb[None]).reshape(-1, 3)
    n = np.linalg.norm(X, axis=1)
    ax = np.concatenate([hs["eq"][:, :3] @ fs["R"][t].T, hb["eq"][:, :3] @ fb["R"][t].T, X[n > 1e-6] / n[n > 1e-6, None]])
    pa, pb = Va @ ax.T, Vb @ ax.T
    ov = np.minimum(pa.max(0) - pb.min(0), pb.max(0) - pa.min(0))
    k = int(np.argmin(ov))
    if ov[k] <= 0:
        return 0.0
    return float(ov[k] / max(pa[:, k].max() - pa[:, k].min(), THICK_MIN))
