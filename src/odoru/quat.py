"""Small vectorised quaternion toolkit.

Quaternions are numpy arrays of shape (..., 4) in (x, y, z, w) order, which is
also the order VMD files store them in. All rotations act on plain coordinate
tuples (v' = q v q*), so the same code works in SMPL's right-handed space and in
MMD's left-handed space; handedness is handled once, in the explicit
coordinate conversion in ``retarget``.
"""

from __future__ import annotations

import numpy as np

IDENTITY = np.array([0.0, 0.0, 0.0, 1.0])


def normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    return q / np.where(n < 1e-12, 1.0, n)


def mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product a*b (apply b first, then a)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        axis=-1,
    )


def conj(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    return q * np.array([-1.0, -1.0, -1.0, 1.0])


def rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vectors v (..., 3) by quaternions q (..., 4)."""
    q = np.asarray(q, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    u = q[..., :3]
    w = q[..., 3:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def from_axis_angle(axis: np.ndarray, angle: np.ndarray | float) -> np.ndarray:
    axis = normalize(np.asarray(axis, dtype=np.float64))
    angle = np.asarray(angle, dtype=np.float64)[..., None]
    return np.concatenate([axis * np.sin(angle / 2), np.cos(angle / 2)], axis=-1)


def from_rotvec(rv: np.ndarray) -> np.ndarray:
    """Axis-angle vectors (..., 3) (SMPL's pose format) to quaternions."""
    rv = np.asarray(rv, dtype=np.float64)
    angle = np.linalg.norm(rv, axis=-1, keepdims=True)
    small = angle < 1e-9
    safe = np.where(small, 1.0, angle)
    xyz = np.where(small, rv / 2.0, rv / safe * np.sin(angle / 2))
    return np.concatenate([xyz, np.cos(angle / 2)], axis=-1)


def to_rotvec(q: np.ndarray) -> np.ndarray:
    q = normalize(q)
    q = np.where(q[..., 3:4] < 0, -q, q)
    s = np.linalg.norm(q[..., :3], axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(s, q[..., 3:4])
    safe = np.where(s < 1e-9, 1.0, s)
    return np.where(s < 1e-9, 2.0 * q[..., :3], q[..., :3] / safe * angle)


def angle_of(q: np.ndarray) -> np.ndarray:
    q = normalize(q)
    return 2.0 * np.arccos(np.clip(np.abs(q[..., 3]), 0.0, 1.0))


def from_euler_deg(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> np.ndarray:
    """Rotation R = Rz * Ry * Rx (x applied first), angles in degrees."""
    qx = from_axis_angle(np.array([1.0, 0, 0]), np.radians(x))
    qy = from_axis_angle(np.array([0, 1.0, 0]), np.radians(y))
    qz = from_axis_angle(np.array([0, 0, 1.0]), np.radians(z))
    return mul(qz, mul(qy, qx))


def between(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Shortest-arc rotation taking direction u to direction v (both (..., 3))."""
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    u = u / np.linalg.norm(u, axis=-1, keepdims=True)
    v = v / np.linalg.norm(v, axis=-1, keepdims=True)
    d = np.sum(u * v, axis=-1, keepdims=True)
    c = np.cross(u, v)
    q = np.concatenate([c, 1.0 + d], axis=-1)
    # antiparallel: rotate 180 degrees about any perpendicular axis
    anti = (1.0 + d) < 1e-8
    if np.any(anti):
        ref = np.where(np.abs(u[..., :1]) < 0.9, np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
        perp = np.cross(u, ref)
        perp = perp / np.linalg.norm(perp, axis=-1, keepdims=True)
        q = np.where(anti, np.concatenate([perp, np.zeros_like(d)], axis=-1), q)
    return normalize(q)


def from_basis(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Quaternion of the rotation whose matrix columns are x, y, z."""
    m = np.stack([x, y, z], axis=-1)
    return from_matrix(m)


def from_matrix(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float64)
    shape = m.shape[:-2]
    m = m.reshape(-1, 3, 3)
    out = np.empty((m.shape[0], 4))
    for i, r in enumerate(m):
        tr = r[0, 0] + r[1, 1] + r[2, 2]
        if tr > 0:
            s = np.sqrt(tr + 1.0) * 2
            out[i] = [(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, 0.25 * s]
        elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
            out[i] = [0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s, (r[2, 1] - r[1, 2]) / s]
        elif r[1, 1] > r[2, 2]:
            s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
            out[i] = [(r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s, (r[0, 2] - r[2, 0]) / s]
        else:
            s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
            out[i] = [(r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s, (r[1, 0] - r[0, 1]) / s]
    return normalize(out.reshape(*shape, 4))


def to_matrix(q: np.ndarray) -> np.ndarray:
    q = normalize(q)
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        axis=-2,
    )


def slerp(a: np.ndarray, b: np.ndarray, t: np.ndarray | float) -> np.ndarray:
    a = normalize(a)
    b = normalize(b)
    t = np.asarray(t, dtype=np.float64)
    if t.ndim < a.ndim:
        t = t[..., None]
    d = np.sum(a * b, axis=-1, keepdims=True)
    b = np.where(d < 0, -b, b)
    d = np.abs(d)
    lin = d > 0.9995
    theta = np.arccos(np.clip(d, -1, 1))
    st = np.sin(theta)
    st = np.where(st < 1e-9, 1.0, st)
    wa = np.where(lin, 1 - t, np.sin((1 - t) * theta) / st)
    wb = np.where(lin, t, np.sin(t * theta) / st)
    return normalize(wa * a + wb * b)


def scale_angle(q: np.ndarray, s: np.ndarray | float) -> np.ndarray:
    """q^s: same axis, angle multiplied by s."""
    s = np.asarray(s, dtype=np.float64)
    if s.ndim:
        s = s[..., None]
    return from_rotvec(to_rotvec(q) * s)


def yaw_only(q: np.ndarray) -> np.ndarray:
    """Keep only the rotation about the vertical (Y) axis (swing-twist split)."""
    q = normalize(q)
    tw = np.zeros_like(q)
    tw[..., 1] = q[..., 1]
    tw[..., 3] = q[..., 3]
    return normalize(np.where(np.linalg.norm(tw, axis=-1, keepdims=True) < 1e-9, IDENTITY, tw))


def continuous(q: np.ndarray) -> np.ndarray:
    """Flip signs along axis 0 so consecutive quaternions stay in one hemisphere."""
    q = np.array(q, dtype=np.float64, copy=True)
    for i in range(1, q.shape[0]):
        d = np.sum(q[i] * q[i - 1], axis=-1)
        q[i] = np.where((d < 0)[..., None], -q[i], q[i])
    return q
