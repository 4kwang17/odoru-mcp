"""Minimal PMX 2.0/2.1 reader and writer (own implementation, no third-party code).

The reader keeps everything odoru needs: bones (with IK and inherit data),
morph names/types (+ vertex offsets), materials, rigid bodies, joints, the
model comment (often holds the terms of use) and vertex positions.
The writer is used to build the demo mannequin.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# bone flags
BONE_TAIL_IS_BONE = 0x0001
BONE_ROTATABLE = 0x0002
BONE_MOVABLE = 0x0004
BONE_VISIBLE = 0x0008
BONE_ENABLED = 0x0010
BONE_IK = 0x0020
BONE_INHERIT_ROT = 0x0100
BONE_INHERIT_TRANS = 0x0200
BONE_FIXED_AXIS = 0x0400
BONE_LOCAL_AXIS = 0x0800
BONE_PHYSICS_AFTER = 0x1000
BONE_EXTERNAL_PARENT = 0x2000


@dataclass
class IKLink:
    bone: int
    limit_min: tuple[float, float, float] | None = None
    limit_max: tuple[float, float, float] | None = None


@dataclass
class Bone:
    name: str
    name_en: str = ""
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    parent: int = -1
    layer: int = 0
    flags: int = BONE_ROTATABLE | BONE_VISIBLE | BONE_ENABLED
    tail_bone: int = -1
    tail_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    inherit_parent: int = -1
    inherit_weight: float = 0.0
    fixed_axis: tuple[float, float, float] | None = None
    local_x: tuple[float, float, float] | None = None
    local_z: tuple[float, float, float] | None = None
    external_key: int = 0
    ik_target: int = -1
    ik_loops: int = 0
    ik_limit: float = 0.0
    ik_links: list[IKLink] = field(default_factory=list)

    @property
    def is_ik(self) -> bool:
        return bool(self.flags & BONE_IK)


@dataclass
class Material:
    name: str
    name_en: str = ""
    diffuse: tuple[float, float, float, float] = (0.8, 0.8, 0.8, 1.0)
    specular: tuple[float, float, float] = (0.0, 0.0, 0.0)
    specular_power: float = 5.0
    ambient: tuple[float, float, float] = (0.4, 0.4, 0.4)
    flags: int = 0x01 | 0x02 | 0x04 | 0x08 | 0x10  # double sided, ground shadow, self shadow map, self shadow, edge
    edge_color: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    edge_size: float = 1.0
    texture: int = -1
    sphere: int = -1
    sphere_mode: int = 0
    shared_toon: int = 1
    toon: int = 0  # shared toon index 0..9 when shared_toon else texture index
    memo: str = ""
    face_count: int = 0  # number of indices (3 per triangle)


@dataclass
class Morph:
    name: str
    name_en: str = ""
    panel: int = 4  # 1 eyebrow, 2 eye, 3 mouth, 4 other
    kind: int = 1  # 0 group, 1 vertex, 2 bone, 3 uv, 8 material ...
    vertex_offsets: list[tuple[int, tuple[float, float, float]]] = field(default_factory=list)
    raw_count: int = 0


@dataclass
class RigidBody:
    name: str
    name_en: str = ""
    bone: int = -1
    group: int = 0
    mask: int = 0xFFFF  # bit set = collides with that group
    shape: int = 0  # 0 sphere, 1 box, 2 capsule
    size: tuple[float, float, float] = (1.0, 1.0, 1.0)
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0)
    mass: float = 1.0
    linear_damping: float = 0.5
    angular_damping: float = 0.5
    restitution: float = 0.0
    friction: float = 0.5
    mode: int = 0  # 0 follow bone, 1 physics, 2 physics + bone position


@dataclass
class Joint:
    name: str
    name_en: str = ""
    rigid_a: int = -1
    rigid_b: int = -1
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0)
    move_min: tuple[float, float, float] = (0.0, 0.0, 0.0)
    move_max: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rot_min: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rot_max: tuple[float, float, float] = (0.0, 0.0, 0.0)
    spring_move: tuple[float, float, float] = (0.0, 0.0, 0.0)
    spring_rot: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass
class DisplayFrame:
    name: str
    name_en: str = ""
    special: int = 0
    items: list[tuple[int, int]] = field(default_factory=list)  # (0 bone | 1 morph, index)


@dataclass
class Vertex:
    position: tuple[float, float, float]
    normal: tuple[float, float, float] = (0.0, 1.0, 0.0)
    uv: tuple[float, float] = (0.0, 0.0)
    bones: tuple[int, ...] = (0,)
    weights: tuple[float, ...] = (1.0,)
    edge_scale: float = 1.0


@dataclass
class PmxModel:
    name: str = ""
    name_en: str = ""
    comment: str = ""
    comment_en: str = ""
    version: float = 2.0
    positions: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    vertices: list[Vertex] = field(default_factory=list)  # only filled by the writer side
    faces: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.int64))
    textures: list[str] = field(default_factory=list)
    materials: list[Material] = field(default_factory=list)
    bones: list[Bone] = field(default_factory=list)
    morphs: list[Morph] = field(default_factory=list)
    frames: list[DisplayFrame] = field(default_factory=list)
    rigid_bodies: list[RigidBody] = field(default_factory=list)
    joints: list[Joint] = field(default_factory=list)

    def bone_index(self, name: str) -> int:
        for i, b in enumerate(self.bones):
            if b.name == name:
                return i
        return -1

    def morph_names(self) -> list[str]:
        return [m.name for m in self.morphs]


class _Reader:
    def __init__(self, data: bytes):
        self.d = data
        self.o = 0
        self.encoding = "utf-16-le"
        self.sizes = {}

    def unpack(self, fmt: str):
        r = struct.unpack_from("<" + fmt, self.d, self.o)
        self.o += struct.calcsize("<" + fmt)
        return r

    def i32(self) -> int:
        return self.unpack("i")[0]

    def u8(self) -> int:
        return self.unpack("B")[0]

    def f32(self) -> float:
        return self.unpack("f")[0]

    def vec(self, n: int) -> tuple[float, ...]:
        return self.unpack(f"{n}f")

    def text(self) -> str:
        n = self.i32()
        raw = self.d[self.o : self.o + n]
        self.o += n
        return raw.decode(self.encoding, errors="replace")

    def index(self, kind: str, unsigned: bool = False) -> int:
        size = self.sizes[kind]
        if unsigned and size in (1, 2):
            fmt = {1: "B", 2: "H"}[size]
        else:
            fmt = {1: "b", 2: "h", 4: "i"}[size]
        return self.unpack(fmt)[0]


def read_pmx(path: str | Path, with_vertex_morph_offsets: bool = True) -> PmxModel:
    data = Path(path).read_bytes()
    r = _Reader(data)
    if data[:4] != b"PMX ":
        raise ValueError(f"{path} is not a PMX file")
    r.o = 4
    version = r.f32()
    nglobals = r.u8()
    g = list(r.unpack(f"{nglobals}B"))
    r.encoding = "utf-16-le" if g[0] == 0 else "utf-8"
    extra_uv = g[1]
    r.sizes = {"vertex": g[2], "texture": g[3], "material": g[4], "bone": g[5], "morph": g[6], "rigid": g[7]}
    m = PmxModel(version=version)
    m.name, m.name_en, m.comment, m.comment_en = r.text(), r.text(), r.text(), r.text()

    nverts = r.i32()
    pos = np.empty((nverts, 3), dtype=np.float32)
    bone_size = {1: "b", 2: "h", 4: "i"}[g[5]]
    bsz = g[5]
    for i in range(nverts):
        pos[i] = struct.unpack_from("<3f", data, r.o)
        r.o += 32 + 16 * extra_uv  # pos, normal, uv, extra uvs
        wtype = data[r.o]
        r.o += 1
        if wtype == 0:
            r.o += bsz
        elif wtype == 1:
            r.o += 2 * bsz + 4
        elif wtype in (2, 4):
            r.o += 4 * bsz + 16
        elif wtype == 3:
            r.o += 2 * bsz + 4 + 36
        else:
            raise ValueError(f"unknown weight type {wtype} at vertex {i}")
        r.o += 4  # edge scale
    del bone_size
    m.positions = pos

    nidx = r.i32()
    vs = g[2]
    fmt = {1: "B", 2: "H", 4: "i"}[vs]
    idx = np.frombuffer(data, dtype={"B": np.uint8, "H": np.uint16, "i": np.int32}[fmt], count=nidx, offset=r.o)
    r.o += nidx * vs
    m.faces = idx.astype(np.int64).reshape(-1, 3)

    m.textures = [r.text() for _ in range(r.i32())]

    for _ in range(r.i32()):
        mat = Material(name=r.text(), name_en=r.text())
        mat.diffuse = r.vec(4)
        mat.specular = r.vec(3)
        mat.specular_power = r.f32()
        mat.ambient = r.vec(3)
        mat.flags = r.u8()
        mat.edge_color = r.vec(4)
        mat.edge_size = r.f32()
        mat.texture = r.index("texture")
        mat.sphere = r.index("texture")
        mat.sphere_mode = r.u8()
        mat.shared_toon = r.u8()
        mat.toon = r.u8() if mat.shared_toon else r.index("texture")
        mat.memo = r.text()
        mat.face_count = r.i32()
        m.materials.append(mat)

    for _ in range(r.i32()):
        b = Bone(name=r.text(), name_en=r.text())
        b.position = r.vec(3)
        b.parent = r.index("bone")
        b.layer = r.i32()
        b.flags = r.unpack("H")[0]
        if b.flags & BONE_TAIL_IS_BONE:
            b.tail_bone = r.index("bone")
        else:
            b.tail_offset = r.vec(3)
        if b.flags & (BONE_INHERIT_ROT | BONE_INHERIT_TRANS):
            b.inherit_parent = r.index("bone")
            b.inherit_weight = r.f32()
        if b.flags & BONE_FIXED_AXIS:
            b.fixed_axis = r.vec(3)
        if b.flags & BONE_LOCAL_AXIS:
            b.local_x = r.vec(3)
            b.local_z = r.vec(3)
        if b.flags & BONE_EXTERNAL_PARENT:
            b.external_key = r.i32()
        if b.flags & BONE_IK:
            b.ik_target = r.index("bone")
            b.ik_loops = r.i32()
            b.ik_limit = r.f32()
            for _ in range(r.i32()):
                link = IKLink(bone=r.index("bone"))
                if r.u8():
                    link.limit_min = r.vec(3)
                    link.limit_max = r.vec(3)
                b.ik_links.append(link)
        m.bones.append(b)

    for _ in range(r.i32()):
        mo = Morph(name=r.text(), name_en=r.text())
        mo.panel = r.u8()
        mo.kind = r.u8()
        n = r.i32()
        mo.raw_count = n
        k = mo.kind
        if k == 0 or k == 9:  # group / flip
            r.o += n * (g[6] + 4)
        elif k == 1:  # vertex
            if with_vertex_morph_offsets:
                for _ in range(n):
                    vi = r.index("vertex", unsigned=True)
                    mo.vertex_offsets.append((vi, r.vec(3)))
            else:
                r.o += n * (g[2] + 12)
        elif k == 2:  # bone
            r.o += n * (g[5] + 28)
        elif 3 <= k <= 7:  # uv
            r.o += n * (g[2] + 16)
        elif k == 8:  # material
            r.o += n * (g[4] + 1 + 4 * 28)
        elif k == 10:  # impulse
            r.o += n * (g[7] + 1 + 24)
        else:
            raise ValueError(f"unknown morph type {k}")
        m.morphs.append(mo)

    for _ in range(r.i32()):
        fr = DisplayFrame(name=r.text(), name_en=r.text())
        fr.special = r.u8()
        for _ in range(r.i32()):
            t = r.u8()
            fr.items.append((t, r.index("bone") if t == 0 else r.index("morph")))
        m.frames.append(fr)

    for _ in range(r.i32()):
        rb = RigidBody(name=r.text(), name_en=r.text())
        rb.bone = r.index("bone")
        rb.group = r.u8()
        rb.mask = r.unpack("H")[0]
        rb.shape = r.u8()
        rb.size = r.vec(3)
        rb.position = r.vec(3)
        rb.rotation = r.vec(3)
        rb.mass, rb.linear_damping, rb.angular_damping, rb.restitution, rb.friction = r.vec(5)
        rb.mode = r.u8()
        m.rigid_bodies.append(rb)

    for _ in range(r.i32()):
        j = Joint(name=r.text(), name_en=r.text())
        _jtype = r.u8()
        j.rigid_a = r.index("rigid")
        j.rigid_b = r.index("rigid")
        j.position = r.vec(3)
        j.rotation = r.vec(3)
        j.move_min, j.move_max = r.vec(3), r.vec(3)
        j.rot_min, j.rot_max = r.vec(3), r.vec(3)
        j.spring_move, j.spring_rot = r.vec(3), r.vec(3)
        m.joints.append(j)
    return m


class _Writer:
    def __init__(self):
        self.parts: list[bytes] = []

    def pack(self, fmt: str, *vals):
        self.parts.append(struct.pack("<" + fmt, *vals))

    def text(self, s: str):
        raw = s.encode("utf-16-le")
        self.pack("i", len(raw))
        self.parts.append(raw)

    def vec(self, v):
        self.pack(f"{len(v)}f", *[float(x) for x in v])

    def bytes(self) -> bytes:
        return b"".join(self.parts)


def write_pmx(model: PmxModel, path: str | Path) -> None:
    """Write PMX 2.0 (UTF-16LE, 4-byte vertex indices, 2-byte other indices)."""
    w = _Writer()
    w.parts.append(b"PMX ")
    w.pack("f", 2.0)
    w.pack("B", 8)
    w.pack("8B", 0, 0, 4, 2, 2, 2, 2, 2)
    w.text(model.name)
    w.text(model.name_en)
    w.text(model.comment)
    w.text(model.comment_en)
    w.pack("i", len(model.vertices))
    for v in model.vertices:
        w.vec(v.position)
        w.vec(v.normal)
        w.vec(v.uv)
        if len(v.bones) == 1:
            w.pack("B", 0)
            w.pack("h", v.bones[0])
        elif len(v.bones) == 2:
            w.pack("B", 1)
            w.pack("hhf", v.bones[0], v.bones[1], v.weights[0])
        else:
            bones = list(v.bones[:4]) + [0] * (4 - len(v.bones[:4]))
            wts = list(v.weights[:4]) + [0.0] * (4 - len(v.weights[:4]))
            w.pack("B", 2)
            w.pack("4h4f", *bones, *wts)
        w.pack("f", v.edge_scale)
    faces = np.asarray(model.faces, dtype=np.int32).reshape(-1)
    w.pack("i", faces.size)
    w.parts.append(faces.astype("<i4").tobytes())
    w.pack("i", len(model.textures))
    for t in model.textures:
        w.text(t)
    w.pack("i", len(model.materials))
    for mat in model.materials:
        w.text(mat.name)
        w.text(mat.name_en)
        w.vec(mat.diffuse)
        w.vec(mat.specular)
        w.pack("f", mat.specular_power)
        w.vec(mat.ambient)
        w.pack("B", mat.flags)
        w.vec(mat.edge_color)
        w.pack("f", mat.edge_size)
        w.pack("hhB", mat.texture, mat.sphere, mat.sphere_mode)
        w.pack("B", mat.shared_toon)
        if mat.shared_toon:
            w.pack("B", mat.toon)
        else:
            w.pack("h", mat.toon)
        w.text(mat.memo)
        w.pack("i", mat.face_count)
    w.pack("i", len(model.bones))
    for b in model.bones:
        w.text(b.name)
        w.text(b.name_en)
        w.vec(b.position)
        w.pack("h", b.parent)
        w.pack("i", b.layer)
        w.pack("H", b.flags)
        if b.flags & BONE_TAIL_IS_BONE:
            w.pack("h", b.tail_bone)
        else:
            w.vec(b.tail_offset)
        if b.flags & (BONE_INHERIT_ROT | BONE_INHERIT_TRANS):
            w.pack("hf", b.inherit_parent, b.inherit_weight)
        if b.flags & BONE_FIXED_AXIS:
            w.vec(b.fixed_axis)
        if b.flags & BONE_LOCAL_AXIS:
            w.vec(b.local_x)
            w.vec(b.local_z)
        if b.flags & BONE_EXTERNAL_PARENT:
            w.pack("i", b.external_key)
        if b.flags & BONE_IK:
            w.pack("hif", b.ik_target, b.ik_loops, b.ik_limit)
            w.pack("i", len(b.ik_links))
            for link in b.ik_links:
                w.pack("h", link.bone)
                if link.limit_min is not None:
                    w.pack("B", 1)
                    w.vec(link.limit_min)
                    w.vec(link.limit_max)
                else:
                    w.pack("B", 0)
    w.pack("i", len(model.morphs))
    for mo in model.morphs:
        w.text(mo.name)
        w.text(mo.name_en)
        w.pack("BB", mo.panel, 1)
        w.pack("i", len(mo.vertex_offsets))
        for vi, off in mo.vertex_offsets:
            w.pack("i", vi)
            w.vec(off)
    w.pack("i", len(model.frames))
    for fr in model.frames:
        w.text(fr.name)
        w.text(fr.name_en)
        w.pack("B", fr.special)
        w.pack("i", len(fr.items))
        for t, i in fr.items:
            w.pack("Bh", t, i)
    w.pack("i", len(model.rigid_bodies))
    for rb in model.rigid_bodies:
        w.text(rb.name)
        w.text(rb.name_en)
        w.pack("hBHB", rb.bone, rb.group, rb.mask, rb.shape)
        w.vec(rb.size)
        w.vec(rb.position)
        w.vec(rb.rotation)
        w.pack("5f", rb.mass, rb.linear_damping, rb.angular_damping, rb.restitution, rb.friction)
        w.pack("B", rb.mode)
    w.pack("i", len(model.joints))
    for j in model.joints:
        w.text(j.name)
        w.text(j.name_en)
        w.pack("Bhh", 0, j.rigid_a, j.rigid_b)
        for v in (j.position, j.rotation, j.move_min, j.move_max, j.rot_min, j.rot_max, j.spring_move, j.spring_rot):
            w.vec(v)
    Path(path).write_bytes(w.bytes())
