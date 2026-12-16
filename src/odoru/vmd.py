"""VMD (Vocaloid Motion Data) writer and reader, own implementation.

Layout (all little endian):
  header  "Vocaloid Motion Data 0002" padded to 30 bytes, model name 20 bytes (Shift-JIS)
  bones   u32 count, then 111 bytes each: name[15] frame u32 pos 3f rot 4f(xyzw) interp[64]
  morphs  u32 count, then 23 bytes each: name[15] frame u32 weight f
  camera  u32 count, then 61 bytes each: frame u32 distance f pos 3f rot 3f interp[24] fov u32 ortho u8
  light   u32 count, then 28 bytes each: frame u32 color 3f direction 3f
  shadow  u32 count, then 9 bytes each: frame u32 mode u8 distance f (raw VMD value)
  ik/show u32 count, then frame u32 show u8 n u32 + n x (ik bone name[20] enabled u8)

Every section is read and written, so a VMD read here and written back keeps its keys, including the
64-byte bone and 24-byte camera interpolation blocks, byte for byte (only key order may change).

Coordinates are MMD's: left-handed, +Y up, the model faces -Z, 1 unit ~ 8 cm.
Names are Shift-JIS (cp932) truncated to the field width without splitting a
double-byte character.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HEADER = b"Vocaloid Motion Data 0002"
CAMERA_MODEL_NAME = "カメラ・照明"

# Linear bezier handles (x1, y1, x2, y2) in MMD's 0..127 space.
LINEAR = (20, 20, 107, 107)


def _enc(name: str, width: int) -> bytes:
    out = b""
    for ch in name:
        b = ch.encode("cp932", errors="replace")
        if len(out) + len(b) > width:
            break
        out += b
    return out.ljust(width, b"\0")


def _dec(raw: bytes) -> str:
    raw = raw.split(b"\0", 1)[0]
    return raw.decode("cp932", errors="replace")


def bone_interp(curves: dict[str, tuple[int, int, int, int]] | None = None) -> bytes:
    """64-byte bone interpolation block. curves maps 'x','y','z','r' to (x1,y1,x2,y2)."""
    c = {k: LINEAR for k in "xyzr"}
    if curves:
        c.update(curves)
    base = [
        c["x"][0], c["y"][0], c["z"][0], c["r"][0],
        c["x"][1], c["y"][1], c["z"][1], c["r"][1],
        c["x"][2], c["y"][2], c["z"][2], c["r"][2],
        c["x"][3], c["y"][3], c["z"][3], c["r"][3],
    ]
    rows = []
    for i in range(4):
        rows.extend(base[i:] + [0] * i)
    return bytes(int(v) & 0x7F for v in rows)


def camera_interp(curves: dict[str, tuple[int, int, int, int]] | None = None) -> bytes:
    """24-byte camera interpolation: x, y, z, rotation, distance, fov; each x1 x2 y1 y2."""
    c = {k: LINEAR for k in ("x", "y", "z", "r", "d", "v")}
    if curves:
        c.update(curves)
    out = []
    for k in ("x", "y", "z", "r", "d", "v"):
        x1, y1, x2, y2 = c[k]
        out += [x1, x2, y1, y2]
    return bytes(int(v) & 0x7F for v in out)


EASE_IN_OUT = (64, 0, 64, 127)
SNAP = (127, 0, 127, 0)  # hold, then jump at the end (rarely useful)


@dataclass
class BoneKey:
    name: str
    frame: int
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    interp: bytes = field(default_factory=bone_interp)


@dataclass
class MorphKey:
    name: str
    frame: int
    weight: float


@dataclass
class CameraKey:
    frame: int
    distance: float  # negative = in front of the target (MMD convention)
    position: tuple[float, float, float]  # look-at target
    rotation: tuple[float, float, float]  # radians (x pitch, y yaw, z roll) as stored in VMD
    fov: int = 30
    perspective: bool = True
    interp: bytes = field(default_factory=camera_interp)


@dataclass
class LightKey:
    frame: int
    color: tuple[float, float, float] = (0.602, 0.602, 0.602)
    direction: tuple[float, float, float] = (-0.5, -1.0, 0.5)


@dataclass
class ShadowKey:
    frame: int
    mode: int = 1  # 0 off, 1 mode 1, 2 mode 2
    distance: float = 0.0  # raw VMD value (MMD's "shadow range" is 10000 - distance * 100000)


@dataclass
class IKKey:
    """Model visibility + IK on/off ("property" key). Step-interpolated: holds until the next key."""

    frame: int
    show: bool = True
    ik: list[tuple[str, bool]] = field(default_factory=list)  # (IK bone name, enabled)


@dataclass
class Motion:
    model_name: str = ""
    bones: list[BoneKey] = field(default_factory=list)
    morphs: list[MorphKey] = field(default_factory=list)
    cameras: list[CameraKey] = field(default_factory=list)
    lights: list[LightKey] = field(default_factory=list)
    shadows: list[ShadowKey] = field(default_factory=list)
    iks: list[IKKey] = field(default_factory=list)

    @property
    def last_frame(self) -> int:
        frames = [k.frame for sec in (self.bones, self.morphs, self.cameras, self.lights, self.shadows, self.iks)
                  for k in sec]
        return max(frames) if frames else 0


def write_vmd(motion: Motion, path: str | Path) -> Path:
    parts = [HEADER.ljust(30, b"\0"), _enc(motion.model_name, 20)]
    parts.append(struct.pack("<I", len(motion.bones)))
    for k in sorted(motion.bones, key=lambda k: (k.frame, k.name)):
        parts.append(_enc(k.name, 15))
        parts.append(struct.pack("<I3f4f", int(k.frame), *map(float, k.position), *map(float, k.rotation)))
        parts.append(k.interp)
    parts.append(struct.pack("<I", len(motion.morphs)))
    for k in sorted(motion.morphs, key=lambda k: (k.frame, k.name)):
        parts.append(_enc(k.name, 15))
        parts.append(struct.pack("<If", int(k.frame), float(k.weight)))
    parts.append(struct.pack("<I", len(motion.cameras)))
    for k in sorted(motion.cameras, key=lambda k: k.frame):
        parts.append(struct.pack("<If3f3f", int(k.frame), float(k.distance), *map(float, k.position), *map(float, k.rotation)))
        parts.append(k.interp)
        parts.append(struct.pack("<IB", int(k.fov), 0 if k.perspective else 1))
    parts.append(struct.pack("<I", len(motion.lights)))
    for k in sorted(motion.lights, key=lambda k: k.frame):
        parts.append(struct.pack("<I3f3f", int(k.frame), *map(float, k.color), *map(float, k.direction)))
    parts.append(struct.pack("<I", len(motion.shadows)))
    for k in sorted(motion.shadows, key=lambda k: k.frame):
        parts.append(struct.pack("<IBf", int(k.frame), int(k.mode) & 0xFF, float(k.distance)))
    parts.append(struct.pack("<I", len(motion.iks)))
    for k in sorted(motion.iks, key=lambda k: k.frame):
        parts.append(struct.pack("<IBI", int(k.frame), 1 if k.show else 0, len(k.ik)))
        for name, on in k.ik:
            parts.append(_enc(name, 20) + struct.pack("<B", 1 if on else 0))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(parts))
    return path


def read_vmd(path: str | Path) -> Motion:
    d = Path(path).read_bytes()
    if not d.startswith(b"Vocaloid Motion Data"):
        raise ValueError(f"{path} is not a VMD file")
    name_len = 20 if d[:30].startswith(HEADER) else 10
    o = 30
    m = Motion(model_name=_dec(d[o : o + name_len]))
    o += name_len

    def count():
        nonlocal o
        if o + 4 > len(d):
            return 0
        (n,) = struct.unpack_from("<I", d, o)
        o += 4
        return n

    for _ in range(count()):
        name = _dec(d[o : o + 15])
        fr, px, py, pz, rx, ry, rz, rw = struct.unpack_from("<I3f4f", d, o + 15)
        interp = d[o + 47 : o + 111]
        m.bones.append(BoneKey(name, fr, (px, py, pz), (rx, ry, rz, rw), interp))
        o += 111
    for _ in range(count()):
        name = _dec(d[o : o + 15])
        fr, wgt = struct.unpack_from("<If", d, o + 15)
        m.morphs.append(MorphKey(name, fr, wgt))
        o += 23
    for _ in range(count()):
        fr, dist, px, py, pz, rx, ry, rz = struct.unpack_from("<If3f3f", d, o)
        interp = d[o + 32 : o + 56]
        fov, ortho = struct.unpack_from("<IB", d, o + 56)
        m.cameras.append(CameraKey(fr, dist, (px, py, pz), (rx, ry, rz), fov, ortho == 0, interp))
        o += 61
    # Light, self-shadow and IK/show sections are optional: many files end early (MMD Tools reads them the same way).
    try:
        for _ in range(count()):
            fr, r, g, b, dx, dy, dz = struct.unpack_from("<I3f3f", d, o)
            m.lights.append(LightKey(fr, (r, g, b), (dx, dy, dz)))
            o += 28
        for _ in range(count()):
            fr, mode, dist = struct.unpack_from("<IBf", d, o)
            m.shadows.append(ShadowKey(fr, mode, dist))
            o += 9
        for _ in range(count()):
            fr, show, n_ik = struct.unpack_from("<IBI", d, o)
            o += 9
            states = []
            for _ in range(n_ik):
                name = _dec(d[o : o + 20])
                (on,) = struct.unpack_from("<B", d, o + 20)
                states.append((name, bool(on)))
                o += 21
            m.iks.append(IKKey(fr, bool(show), states))
    except struct.error:
        pass
    return m


def bone_tracks(motion: Motion) -> dict[str, list[BoneKey]]:
    tracks: dict[str, list[BoneKey]] = {}
    for k in motion.bones:
        tracks.setdefault(k.name, []).append(k)
    for v in tracks.values():
        v.sort(key=lambda k: k.frame)
    return tracks


def bone_curves(interp: bytes) -> np.ndarray:
    """(4, 4) Bezier handles (x1, y1, x2, y2) in 0..1 for the x, y, z and rotation curves of a 64-byte block.

    Curve c is read from row c at stride 4 (bytes 16c, 16c+4, 16c+8, 16c+12), the way MMD Tools imports it;
    for well-formed blocks this equals reading x1/y1/x2/y2 from bytes c, c+4, c+8, c+12. Bytes are clamped to
    MMD's 0..127 range. A block shorter than 64 bytes is treated as linear."""
    if len(interp) < 64:
        return np.tile(np.array(LINEAR, dtype=np.float64) / 127.0, (4, 1))
    b = np.frombuffer(bytes(interp[:64]), dtype=np.uint8).astype(np.float64)
    return np.clip(b.reshape(4, 4, 4)[:, :, 0], 0, 127) / 127.0


def bezier_ease(a: np.ndarray, h: np.ndarray) -> np.ndarray:
    """MMD's Bezier easing. a: time fractions (M,) in 0..1; h: handles (M, 4) = (x1, y1, x2, y2) in 0..1.

    Solves Bx(s) = a for the curve (0,0) (x1,y1) (x2,y2) (1,1) by bisection (x is monotonic for handles in
    0..1) and returns By(s). Linear handles (x1 == y1 and x2 == y2) return a unchanged, exactly."""
    a = np.asarray(a, dtype=np.float64)
    x1, y1, x2, y2 = (h[:, i] for i in range(4))
    linear = (x1 == y1) & (x2 == y2)
    if linear.all():
        return a.copy()
    lo = np.zeros_like(a)
    hi = np.ones_like(a)
    for _ in range(48):  # 2**-48 ~ 3.6e-15
        s = 0.5 * (lo + hi)
        u = 1.0 - s
        bx = 3 * u * u * s * x1 + 3 * u * s * s * x2 + s ** 3
        below = bx < a
        lo = np.where(below, s, lo)
        hi = np.where(below, hi, s)
    s = 0.5 * (lo + hi)
    u = 1.0 - s
    by = 3 * u * u * s * y1 + 3 * u * s * s * y2 + s ** 3
    return np.where(linear, a, by)


def sample_bone_tracks(motion: Motion, n_frames: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per-frame (positions (N,3), quaternions (N,4)) for every keyed bone.

    Between two keys each channel follows the Bezier curve stored in the later key (VMD convention): x, y, z
    position lerp and rotation slerp with their own eased fractions. Before the first key the first pose is held,
    after the last key the last pose."""
    from . import quat

    out = {}
    t = np.arange(n_frames, dtype=np.float64)
    for name, keys in bone_tracks(motion).items():
        frames = np.array([k.frame for k in keys], dtype=np.float64)
        pos = np.array([k.position for k in keys], dtype=np.float64)
        rot = quat.continuous(np.array([k.rotation for k in keys], dtype=np.float64))
        curves = np.stack([bone_curves(k.interp) for k in keys])  # (K, 4 curves, 4 handles)
        idx = np.clip(np.searchsorted(frames, t, side="right") - 1, 0, len(frames) - 1)
        nxt = np.clip(idx + 1, 0, len(frames) - 1)
        span = np.maximum(frames[nxt] - frames[idx], 1e-9)
        a = np.clip((t - frames[idx]) / span, 0.0, 1.0)
        a = np.where(nxt == idx, 0.0, a)
        h = curves[nxt]
        ax = np.stack([bezier_ease(a, h[:, c]) for c in range(3)], axis=-1)
        P = pos[idx] + (pos[nxt] - pos[idx]) * ax
        R = quat.slerp(rot[idx], rot[nxt], bezier_ease(a, h[:, 3]))
        out[name] = (P, R)
    return out


def reduce_keys(values: np.ndarray, tol: float, is_quat: bool = False, max_gap: int = 30) -> list[int]:
    """Greedy keyframe reduction: indices to keep so linear/slerp interpolation stays within tol.

    values: (N, D). For quaternions tol is an angle in radians.
    """
    from . import quat

    n = len(values)
    if n <= 2:
        return list(range(n))
    keep = [0]
    start = 0
    i = 2
    while i < n:
        seg = np.arange(start + 1, i)
        a = (seg - start) / (i - start)
        if is_quat:
            interp = quat.slerp(np.repeat(values[start][None], len(seg), 0), np.repeat(values[i][None], len(seg), 0), a)
            err = quat.angle_of(quat.mul(quat.conj(interp), values[seg])).max()
        else:
            interp = values[start] + (values[i] - values[start]) * a[:, None]
            err = np.abs(interp - values[seg]).max()
        if err > tol or i - start > max_gap:
            keep.append(i - 1)
            start = i - 1
        i += 1
    keep.append(n - 1)
    return keep
