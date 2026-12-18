#!/usr/bin/env python
"""Build the DROID evaluation pack read by droid/eval.py from PointWorld-DROID, the DROID videos and our clip list.

We distribute only the clip list `droid_eval_list.npz` (format below). It names the 6,966 evaluated clips and holds our
masks; everything else is read from:
  --pointworld       the restored PointWorld-DROID release (the directory holding flows-fs-optimized/): 3D tracks,
                     cameras, joint and gripper states (https://huggingface.co/datasets/nvidia/PointWorld-DROID)
  --pointworld-code  a checkout of https://github.com/NVlabs/PointWorld (with its dependencies installed): its robot
                     sampler turns the joint and gripper states into 500 gripper surface points, as PointWorld does
  --videos           the external-camera videos of DROID, <videos>/<episode>/<serial>.mp4; missing ones are downloaded
                     from DROID's public bucket (6,524 videos, 83.5 GB)
Frame 0 of every view (the full video frame squashed to 256x256) is encoded with the tokenizer of --ckpt on one GPU.

    python droid/prepare.py --list data/droid_eval_list.npz --pointworld /data/PointWorld-DROID/droid \
        --pointworld-code /code/PointWorld --videos data/droid_videos --ckpt checkpoints/droid --out data/droid_eval

Clip list (plain numpy.load, no pickle): `keys` = `<episode>-<clip>` in PointWorld-DROID's names; per clip `<key>/...`:
  <key>/serials (V,)       camera serials, the order of the views
  <key>/seed ()            sampling seed of the clip
  <key>/mp4_frame (V,)     frame of the camera's DROID video that is the clip's frame 0
  <key>/n_tracks (V,)      number of PointWorld tracks of the camera in this clip (scene_flows axis 1)
  <key>/query, <key>/object  per view, a mask over the camera's tracks (np.packbits, views concatenated, ceil(n/8) bytes
                           each): the points the read-out follows (all annotated points of the view) and the scored
                           object points (a subset)
  <key>/scored (11,P)      scored entries of the object points, ordered by view, then track
  <key>/moving (P,)        the point really moves (> 2 cm from its frame-0 position at an annotated frame)
"""
import argparse
import collections
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context

import cv2
import h5py
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

LIST_FORMAT = "phystate-droid-eval-list-v1"
PACK_FORMAT = "phystate-droid-eval-v1"
DROID_RAW = "https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/"
RES, JPEG_Q, N_GRIPPER = 256, 92, 500
PW_W, PW_H = 320, 180                          # PointWorld intrinsics are for 320x180 frames
CLIPS_PER_FILE = 100
_SAMPLER = None


def load_list(path, limit=0):
    z = np.load(path, allow_pickle=False)
    assert str(z["format"]) == LIST_FORMAT, f"{path} is not a {LIST_FORMAT} file"
    keys = [str(k) for k in z["keys"]]
    clips = []
    for key in keys[:limit] if limit else keys:
        c = {n: z[f"{key}/{n}"] for n in ("serials", "seed", "mp4_frame", "n_tracks", "query", "object", "scored",
                                          "moving")}
        c.update(key=key, episode=key.rsplit("-", 1)[0], clip=key.rsplit("-", 1)[1],
                 serials=[str(s) for s in c["serials"]])
        clips.append(c)
    return clips


def unpack(bits, n_tracks):
    out, o = [], 0
    for n in n_tracks:
        nb = (int(n) + 7) // 8
        out.append(np.unpackbits(bits[o:o + nb], count=int(n)).astype(bool))
        o += nb
    return out


# ------------------------------------------------------------------------------------------------------- DROID videos

def video_url(flows_h5, serial):
    with h5py.File(flows_h5, "r") as h:
        scene = str(h.attrs["scene_path"])                 # gs://gresearch/robotics/droid_raw/1.0.1/<lab>/success/...
    return DROID_RAW + urllib.parse.quote(scene.split("droid_raw/1.0.1/")[1] + f"recordings/MP4/{serial}.mp4")


def fetch(job):
    url, out = job
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for attempt in range(5):
        try:
            urllib.request.urlretrieve(url, out + ".part")
            os.replace(out + ".part", out)
            return os.path.getsize(out)
        except OSError as e:
            if attempt == 4:
                raise RuntimeError(f"download failed: {url}") from e
            time.sleep(2 ** attempt)


def frame_jpegs(path, frames):
    """Frame indices of an MP4 -> {index: q92 JPEG of the full frame squashed to 256x256}, decoding sequentially."""
    cap = cv2.VideoCapture(path)
    todo, out, j = sorted(set(frames)), {}, 0
    while todo:
        assert cap.grab(), f"{path}: cannot read frame {j}"
        if j == todo[0]:
            sm = cv2.resize(cap.retrieve()[1], (RES, RES), interpolation=cv2.INTER_AREA)
            out[todo.pop(0)] = cv2.imencode(".jpg", sm, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_Q])[1].tobytes()
        j += 1
    cap.release()
    return out


# -------------------------------------------------------------------------------------------- pack fields (CPU)

def _init_worker(pointworld_code):
    global _SAMPLER
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    sys.path.insert(0, pointworld_code)
    from robot_sampler import RobotSampler
    _SAMPLER = RobotSampler(os.path.join(pointworld_code, "assets/franka_description/franka_panda_robotiq_2f85.urdf"),
                            gripper_only=True, device="cpu")
    _SAMPLER.presample(N_GRIPPER, seed=0)


def gripper(joints, opening):
    """PointWorld's forward kinematics: (T,7) joint and (T,) gripper positions -> (T,500,3) points, unit normals."""
    from robot_sampler import build_robotiq_joint_dict
    jd = {f"panda_joint{i + 1}": torch.as_tensor(joints[:, i], dtype=torch.float32) for i in range(7)}
    jd.update(build_robotiq_joint_dict(torch.as_tensor(opening, dtype=torch.float32).reshape(-1), _SAMPLER.joint_names))
    pts, _, nrm = _SAMPLER.compute_points(jd)
    nrm = nrm / nrm.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return pts.numpy().astype(np.float16), nrm.numpy().astype(np.float16)


def clip_record(c, g, jpg):
    qmask, omask = unpack(c["query"], c["n_tracks"]), unpack(c["object"], c["n_tracks"])
    K, E, q, gt, ov, oq = [], [], [], [], [], []
    for v, s in enumerate(c["serials"]):
        cam = g[f"camera_{s}_ext"]
        flows = cam["scene_flows"][:].astype(np.float32)                          # (11,N,3) world, metres
        assert flows.shape[1] == c["n_tracks"][v], f"{c['key']} camera {s}: {flows.shape[1]} tracks, list has " \
                                                    f"{c['n_tracks'][v]}"
        k = cam["intrinsic"][:].astype(np.float64)
        k[0, 0] *= RES / PW_W
        k[0, 2] *= RES / PW_W
        k[1, 1] *= RES / PW_H
        k[1, 2] *= RES / PW_H
        K.append(k.astype(np.float32))
        E.append(cam["extrinsic"][:].astype(np.float32))
        qi, oi = np.flatnonzero(qmask[v]), np.flatnonzero(omask[v])
        q.append(flows[0, qi])
        gt.append(flows[:, oi])
        ov.append(np.full(len(oi), v, np.int8))
        oq.append(np.searchsorted(qi, oi).astype(np.int32))
    pts, nrm = gripper(g["joint_positions"][:], g["gripper_positions"][:])
    views = [jpg[(s, int(f))] for s, f in zip(c["serials"], c["mp4_frame"])]
    return dict(serials=np.array(c["serials"]), seed=np.int64(c["seed"]), K=np.stack(K), E=np.stack(E),
                gripper_pts=pts, gripper_nrm=nrm, grip=g["gripper_positions"][:].astype(np.float32),
                query_pts=np.concatenate(q), query_count=np.array([m.sum() for m in qmask], np.int32),
                obj_view=np.concatenate(ov), obj_query=np.concatenate(oq),
                gt=np.ascontiguousarray(np.concatenate(gt, axis=1)), scored=c["scored"], moving=c["moving"],
                rgb0_jpeg=np.frombuffer(b"".join(views), np.uint8),
                rgb0_offsets=np.cumsum([0] + [len(b) for b in views]).astype(np.int64))


def build_episode(job):
    episode, clips, pointworld, videos = job
    wants = collections.defaultdict(set)
    for c in clips:
        for s, f in zip(c["serials"], c["mp4_frame"]):
            wants[s].add(int(f))
    jpg = {(s, f): b for s, fs in wants.items()
           for f, b in frame_jpegs(os.path.join(videos, episode, f"{s}.mp4"), fs).items()}
    with h5py.File(os.path.join(pointworld, "flows-fs-optimized", f"{episode}_flows.h5"), "r") as h:
        return [(c["key"], clip_record(c, h[c["clip"]], jpg)) for c in clips]


# ------------------------------------------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--list", required=True, help="droid_eval_list.npz")
    ap.add_argument("--pointworld", required=True, help="restored PointWorld-DROID directory with flows-fs-optimized/")
    ap.add_argument("--pointworld-code", required=True, help="checkout of github.com/NVlabs/PointWorld")
    ap.add_argument("--videos", required=True, help="DROID videos, <videos>/<episode>/<serial>.mp4 (missing: downloaded)")
    ap.add_argument("--ckpt", required=True, help="the droid model, e.g. checkpoints/droid")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16, help="CPU processes (video decoding, forward kinematics)")
    ap.add_argument("--download-workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="first N clips only")
    a = ap.parse_args()
    t0 = time.time()
    clips = load_list(a.list, a.limit)
    by_ep = collections.defaultdict(list)
    for c in clips:
        by_ep[c["episode"]].append(c)
    flows = {e: os.path.join(a.pointworld, "flows-fs-optimized", f"{e}_flows.h5") for e in by_ep}
    missing = [e for e, f in flows.items() if not os.path.exists(f)]
    assert not missing, f"{len(missing)} episodes are missing from {a.pointworld}/flows-fs-optimized, e.g. {missing[0]}"
    print(f"{len(clips)} clips from {len(by_ep)} episodes", flush=True)

    need = sorted({(c["episode"], s) for c in clips for s in c["serials"]})
    todo = [(e, s) for e, s in need if not os.path.exists(os.path.join(a.videos, e, f"{s}.mp4"))]
    print(f"{len(need)} DROID videos needed, {len(todo)} to download", flush=True)
    if todo:
        with ThreadPoolExecutor(a.download_workers) as ex:
            done = 0
            for i, n in enumerate(ex.map(fetch, [(video_url(flows[e], s), os.path.join(a.videos, e, f"{s}.mp4"))
                                                 for e, s in todo])):
                done += n
                if (i + 1) % 200 == 0 or i + 1 == len(todo):
                    print(f"  {i + 1}/{len(todo)} videos, {done / 1e9:.1f} GB | {(time.time() - t0) / 60:.1f} min",
                          flush=True)

    recs = {}
    jobs = [(e, cs, a.pointworld, a.videos) for e, cs in sorted(by_ep.items(), key=lambda kv: -len(kv[1]))]
    with get_context("spawn").Pool(a.workers, initializer=_init_worker, initargs=(a.pointworld_code,)) as pool:
        for i, part in enumerate(pool.imap_unordered(build_episode, jobs)):
            recs.update(part)
            if (i + 1) % 500 == 0 or i + 1 == len(jobs):
                print(f"  {i + 1}/{len(jobs)} episodes | {(time.time() - t0) / 60:.1f} min", flush=True)

    from phystate import PhyState
    model = PhyState.from_pretrained(a.ckpt, rgb_decoder=False)
    views = [(key, v) for key in recs for v in range(len(recs[key]["serials"]))]
    z0 = {}
    for s in range(0, len(views), 64):
        batch = views[s:s + 64]
        frames = []
        for key, v in batch:
            o = recs[key]["rgb0_offsets"]
            frames.append(cv2.imdecode(recs[key]["rgb0_jpeg"][o[v]:o[v + 1]], cv2.IMREAD_COLOR)[..., ::-1])
        z = model.encode(np.stack(frames)).half().cpu().numpy()
        for (key, v), zz in zip(batch, z):
            z0[(key, v)] = zz
    for key, r in recs.items():
        r["z0"] = np.stack([z0[(key, v)] for v in range(len(r["serials"]))])
    print(f"encoded {len(views)} views | {(time.time() - t0) / 60:.1f} min", flush=True)

    os.makedirs(a.out, exist_ok=True)
    keys = [c["key"] for c in clips]
    files = []
    for i in range(0, len(keys), CLIPS_PER_FILE):
        part = keys[i:i + CLIPS_PER_FILE]
        arrays = {"keys": np.array(part)}
        for key in part:
            arrays.update({f"{key}/{n}": v for n, v in recs[key].items()})
        files.append(f"clips_{i // CLIPS_PER_FILE:03d}.npz")
        np.savez_compressed(os.path.join(a.out, files[-1]), **arrays)
    scored = [(recs[k]["scored"], recs[k]["moving"]) for k in keys]
    stats = dict(clips=len(keys), clips_two_views=sum(len(recs[k]["serials"]) == 2 for k in keys), views=len(views),
                 query_points=int(sum(recs[k]["query_count"].sum() for k in keys)),
                 object_points=int(sum(len(m) for _, m in scored)),
                 entries_all=int(sum(s.sum() for s, _ in scored)),
                 entries_moving=int(sum(s[:, m].sum() for s, m in scored)),
                 entries_static=int(sum(s[:, ~m].sum() for s, m in scored)))
    json.dump(dict(format=PACK_FORMAT, frames=11, aspect_ratio=PW_W / PW_H, decode_chunk=8192, real_move_m=0.02,
                   files=files, stats=stats), open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(f"{stats} -> {a.out} | {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
