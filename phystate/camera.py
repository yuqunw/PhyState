"""Camera-motion conditioning of the Kubric dynamics model.

rel9[t] = 10 * [R_{t-1}^T (c_t - c_{t-1}) ; 6D(R_{t-1}^T R_t) - 6D(I)], rel9[0] = 0, where (R_t, c_t) is the
camera-to-world rotation and camera centre of frame t in the axes the model was trained with: Blender / OpenGL
camera axes (x right, y up, z backward), as Kubric's `matrix_world`. 6D(R) = the first two columns of R.
A static camera gives rel9 = 0 for every frame.
"""
import numpy as np
import torch

POSE_SCALE = 10.0
_ID6 = np.array([1, 0, 0, 0, 1, 0], np.float64)
OPENCV_TO_OPENGL = np.diag([1.0, -1.0, -1.0, 1.0])


def rel9(cam2world, convention="opengl"):
    """cam2world (T,4,4) camera-to-world matrices -> (T,9) float32 tensor.
    convention: axes of the camera frame in `cam2world`, 'opengl' (Kubric / Blender) or 'opencv' (x right,
    y down, z forward; converted)."""
    mw = np.asarray(cam2world, np.float64)
    if convention == "opencv":
        mw = mw @ OPENCV_TO_OPENGL
    elif convention != "opengl":
        raise ValueError(convention)
    T = mw.shape[0]
    out = np.zeros((T, 9), np.float32)
    R, t = mw[:, :3, :3], mw[:, :3, 3]
    R_rel = np.einsum("tij,tik->tjk", R[:-1], R[1:])                 # R_{t-1}^T R_t
    t_rel = np.einsum("tij,ti->tj", R[:-1], t[1:] - t[:-1])          # R_{t-1}^T (c_t - c_{t-1})
    r6 = R_rel[:, :, :2].transpose(0, 2, 1).reshape(T - 1, 6)
    out[1:] = POSE_SCALE * np.concatenate([t_rel, r6 - _ID6], 1)
    return torch.from_numpy(out)
