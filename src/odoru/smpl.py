"""SMPL-layout skeleton (24 joints) without the SMPL body model.

odoru never needs the (non-commercial) SMPL model file: motion engines such as
EDGE output per-joint local rotations + root translation, and those only need
a kinematic tree and rough rest offsets. The offset table below is a generic,
rounded adult skeleton in the SMPL joint layout (metres, T-pose), written for
this project; it is close to, but not derived byte-for-byte from, SMPL's mean
skeleton. SMPL space: right-handed, +Y up, the body faces +Z, the body's left
is +X.
"""

from __future__ import annotations

import collections
import importlib
import pickle
from pathlib import Path

import numpy as np

from . import quat

JOINTS = [
    "pelvis", "l_hip", "r_hip", "spine1", "l_knee", "r_knee", "spine2", "l_ankle",
    "r_ankle", "spine3", "l_foot", "r_foot", "neck", "l_collar", "r_collar", "head",
    "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hand", "r_hand",
]
J = {n: i for i, n in enumerate(JOINTS)}
PARENTS = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21])

OFFSETS = np.array(
    [
        [0.00, 0.00, 0.00],
        [0.06, -0.09, -0.01],
        [-0.06, -0.09, -0.01],
        [0.00, 0.11, -0.02],
        [0.04, -0.38, 0.00],
        [-0.04, -0.38, 0.00],
        [0.00, 0.13, 0.01],
        [-0.01, -0.42, -0.04],
        [0.01, -0.42, -0.04],
        [0.00, 0.06, 0.00],
        [0.03, -0.06, 0.12],
        [-0.03, -0.06, 0.12],
        [0.00, 0.21, -0.03],
        [0.07, 0.11, -0.02],
        [-0.07, 0.11, -0.02],
        [0.00, 0.09, 0.05],
        [0.11, 0.05, -0.01],
        [-0.11, 0.05, -0.01],
        [0.26, 0.00, -0.02],
        [-0.26, 0.00, -0.02],
        [0.25, 0.01, -0.01],
        [-0.25, 0.01, -0.01],
        [0.09, -0.01, -0.01],
        [-0.09, -0.01, -0.01],
    ]
)

THIGH = float(np.linalg.norm(OFFSETS[J["l_knee"]]))
SHIN = float(np.linalg.norm(OFFSETS[J["l_ankle"]]))
LEG = THIGH + SHIN
ANKLE_HEIGHT = 0.08  # ankle joint above the floor when standing
STAND_PELVIS = ANKLE_HEIGHT - (OFFSETS[1, 1] + OFFSETS[4, 1] + OFFSETS[7, 1])


def fk(local_rot: np.ndarray, trans: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """local_rot (N,24,4), trans (N,3) -> world positions (N,24,3), world rotations (N,24,4)."""
    n = local_rot.shape[0]
    wr = np.zeros((n, 24, 4))
    wp = np.zeros((n, 24, 3))
    for j in range(24):
        p = PARENTS[j]
        if p < 0:
            wr[:, j] = local_rot[:, j]
            wp[:, j] = trans
        else:
            wr[:, j] = quat.mul(wr[:, p], local_rot[:, j])
            wp[:, j] = wp[:, p] + quat.rotate(wr[:, p], np.broadcast_to(OFFSETS[j], (n, 3)))
    return wp, wr


def _numpy_attr(sub: str, name: str):
    for mod in (f"numpy._core.{sub}", f"numpy.core.{sub}"):  # numpy 2 moved numpy.core -> numpy._core
        try:
            return getattr(importlib.import_module(mod), name)
        except (ImportError, AttributeError):
            continue
    raise pickle.UnpicklingError(f"numpy has no {sub}.{name}")


def _latin1_encode(obj, encoding="latin1"):
    """Protocol-2 pickles written by Python 3 store bytes as _codecs.encode(str, 'latin1'); allow only that codec."""
    if str(encoding).lower().replace("-", "").replace("_", "") not in ("latin1", "iso88591"):
        raise ValueError(f"refusing _codecs.encode with codec {encoding!r} in a motion pickle")
    return obj.encode("latin1")


class _MotionUnpickler(pickle.Unpickler):
    """Loads only numpy arrays/dtypes/scalars and builtin containers and scalars. Anything else, e.g. a
    __reduce__ that names os.system, is refused in find_class, before any object is built or called."""

    BUILTINS = {"dict", "list", "tuple", "set", "frozenset", "int", "float", "complex", "bool", "str", "bytes",
                "bytearray"}
    NUMPY = {("multiarray", "_reconstruct"), ("multiarray", "scalar"), ("numeric", "_frombuffer")}

    def find_class(self, module: str, name: str):
        if module in ("builtins", "__builtin__") and name in self.BUILTINS:
            return getattr(__import__("builtins"), name)
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module == "numpy" and name in ("ndarray", "dtype"):
            return getattr(np, name)
        for prefix in ("numpy.core.", "numpy._core."):
            if module.startswith(prefix) and (module[len(prefix):], name) in self.NUMPY:
                return _numpy_attr(module[len(prefix):], name)
        if module == "_codecs" and name == "encode":
            return _latin1_encode
        raise ValueError(f"refusing to unpickle {module}.{name}: a motion .pkl may only contain numpy arrays and "
                         "plain dicts/lists/numbers (re-save it with numpy.savez to load it as .npz)")

    def persistent_load(self, pid):  # noqa: ARG002
        raise ValueError("refusing a motion pickle with persistent ids")


def safe_load_pickle(path: str | Path):
    """pickle.load restricted to numpy arrays and builtin containers/scalars (no code execution)."""
    with open(path, "rb") as f:
        return _MotionUnpickler(f, encoding="latin1").load()


def load_smpl_motion(path: str | Path, fps: float | None = None, up_axis: str = "y", target_fps: float = 30.0):
    """Load SMPL motion from .pkl/.npz (EDGE / AIST++ / AMASS style keys).

    Accepts smpl_poses|poses|pose (N,72+) axis-angle or (N,24,3), and
    smpl_trans|trans|transl (N,3). Returns (local quats (M,24,4), trans (M,3), fps).
    .pkl files go through a restricted unpickler (numpy arrays and plain containers only); anything that would
    import other code raises ValueError without running it. AIST++ files carry no fps key: pass fps=60.
    """
    path = Path(path)
    if path.suffix == ".npz":
        data = dict(np.load(path, allow_pickle=False))
    else:
        data = safe_load_pickle(path)
        if not isinstance(data, dict):
            raise ValueError(f"{path}: expected a dict of arrays in the pickle, got {type(data).__name__}")
    poses = None
    for k in ("smpl_poses", "poses", "pose", "full_pose_aa"):
        if k in data:
            poses = np.asarray(data[k], dtype=np.float64)
            break
    if poses is None:
        raise ValueError(f"no SMPL pose array in {path} (expected smpl_poses/poses)")
    trans = None
    for k in ("smpl_trans", "trans", "transl"):
        if k in data:
            trans = np.asarray(data[k], dtype=np.float64)
            break
    poses = poses.reshape(poses.shape[0], -1)[:, :72].reshape(-1, 24, 3)
    if trans is None:
        trans = np.zeros((poses.shape[0], 3))
        trans[:, 1] = STAND_PELVIS
    if "smpl_scaling" in data:  # AIST++ stores translation in cm-scale units with a scaling factor
        trans = trans / float(np.asarray(data["smpl_scaling"]).reshape(-1)[0])
    if fps is None:
        for k in ("fps", "mocap_framerate", "frame_rate"):
            if k in data:
                fps = float(np.asarray(data[k]).reshape(-1)[0])
                break
    fps = fps or 30.0
    q = quat.from_rotvec(poses)
    if up_axis.lower() == "z":  # Z-up (AMASS) -> Y-up: rotate -90 deg about X
        fix = quat.from_axis_angle(np.array([1.0, 0, 0]), -np.pi / 2)
        q[:, 0] = quat.mul(np.broadcast_to(fix, q[:, 0].shape), q[:, 0])
        trans = quat.rotate(np.broadcast_to(fix, (len(trans), 4)), trans)
    if abs(fps - target_fps) > 1e-3:
        n_out = int(np.floor((len(q) - 1) * target_fps / fps)) + 1
        t = np.arange(n_out) * fps / target_fps
        i0 = np.clip(np.floor(t).astype(int), 0, len(q) - 1)
        i1 = np.clip(i0 + 1, 0, len(q) - 1)
        a = t - i0
        q = quat.slerp(q[i0], q[i1], np.repeat(a[:, None], 24, 1))
        trans = trans[i0] + (trans[i1] - trans[i0]) * a[:, None]
        fps = target_fps
    return quat.normalize(q), trans, fps
