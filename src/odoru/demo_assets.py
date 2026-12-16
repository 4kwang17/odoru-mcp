"""License-clean demo assets generated from code (CC0, like everything this module outputs).

* make_mannequin(): an original MMD-standard-boned mannequin .pmx — kokeshi-style
  head with a painted face, ponytail and pleat-less skirt on physics, あいうえお /
  まばたき / 笑い / にっこり vertex morphs, 足ＩＫ/つま先ＩＫ, rigid bodies + joints.
* make_song(): a 15.5 s, 128 BPM synth-pop loop (intro, build, drop) with a
  formant-synthesised voice singing "o-do-ru o-do-ru mi-n-na-de o-do-ru".
"""

from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np

from .pmx import (
    BONE_ENABLED, BONE_IK, BONE_MOVABLE, BONE_ROTATABLE, BONE_TAIL_IS_BONE, BONE_VISIBLE,
    Bone, DisplayFrame, IKLink, Joint, Material, Morph, PmxModel, RigidBody, Vertex, write_pmx,
)

ROT = BONE_ROTATABLE | BONE_VISIBLE | BONE_ENABLED
MOVE = ROT | BONE_MOVABLE

PALETTE = {
    "skin": (0.98, 0.90, 0.80),
    "hair": (0.10, 0.10, 0.15),
    "indigo": (0.17, 0.23, 0.45),
    "vermilion": (0.90, 0.30, 0.20),
    "gold": (0.96, 0.76, 0.26),
    "ink": (0.09, 0.07, 0.10),
    "mouth": (0.50, 0.10, 0.14),
    "cheek": (1.00, 0.62, 0.62),
    "sock": (0.96, 0.95, 0.93),
    "shoe": (0.20, 0.13, 0.12),
}


# ----------------------------------------------------------------------------- geometry helpers
# Winding: the builders below emit faces clockwise-from-outside in MMD's left-handed space; they are
# reversed once at assembly so that, after MMD Tools' axis swap, Blender's geometric normals agree with
# the stored vertex normals (same as real MMD models; outlines/backface culling depend on it).
class MeshBuilder:
    def __init__(self):
        self.parts: dict[str, list] = {}

    def add(self, material: str, verts, faces, bones, weights):
        """verts (n,3); faces (m,3) local indices; bones/weights: per-vertex tuples. Unused vertices are dropped."""
        verts, faces = np.asarray(verts, float), np.asarray(faces, int)
        used = np.unique(faces)
        if len(used) < len(verts):
            remap = -np.ones(len(verts), int)
            remap[used] = np.arange(len(used))
            verts, faces = verts[used], remap[faces]
            bones, weights = [bones[i] for i in used], [weights[i] for i in used]
        self.parts.setdefault(material, []).append((verts, faces, bones, weights))


def _frame(axis):
    axis = axis / np.linalg.norm(axis)
    ref = np.array([0, 0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0, 0])
    u = np.cross(axis, ref)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    return u, v


def tube(a, b, ra, rb, seg=14, rings=6, cap=True, squash=(1.0, 1.0)):
    a, b = np.asarray(a, float), np.asarray(b, float)
    axis = b - a
    u, v = _frame(axis)
    verts, faces, ts = [], [], []
    for i in range(rings + 1):
        t = i / rings
        r = ra + (rb - ra) * t
        c = a + axis * t
        for j in range(seg):
            ang = 2 * math.pi * j / seg
            verts.append(c + r * (math.cos(ang) * u * squash[0] + math.sin(ang) * v * squash[1]))
            ts.append(t)
    for i in range(rings):
        for j in range(seg):
            p0 = i * seg + j
            p1 = i * seg + (j + 1) % seg
            p2 = p0 + seg
            p3 = p1 + seg
            faces += [(p0, p2, p1), (p1, p2, p3)]
    if cap:
        for end, t, flip in ((a, 0.0, True), (b, 1.0, False)):
            ci = len(verts)
            verts.append(end)
            ts.append(t)
            base = 0 if t == 0 else rings * seg
            for j in range(seg):
                f = (ci, base + j, base + (j + 1) % seg)
                faces.append(f if flip else (f[0], f[2], f[1]))
    return np.array(verts), np.array(faces), np.array(ts)


def ellipsoid(c, r, seg=20, rings=12):
    c = np.asarray(c, float)
    verts, faces = [], []
    for i in range(rings + 1):
        th = math.pi * i / rings
        for j in range(seg):
            ph = 2 * math.pi * j / seg
            verts.append(c + np.array([r[0] * math.sin(th) * math.cos(ph), r[1] * math.cos(th), r[2] * math.sin(th) * math.sin(ph)]))
    for i in range(rings):
        for j in range(seg):
            p0 = i * seg + j
            p1 = i * seg + (j + 1) % seg
            faces += [(p0, p0 + seg, p1), (p1, p0 + seg, p1 + seg)]
    return np.array(verts), np.array(faces)


HEAD_C = np.array([0.0, 16.9, 0.0])
HEAD_R = np.array([1.75, 1.65, 1.72])


def on_face(x, y, lift=0.02):
    """Point on the front (-Z) of the head ellipsoid."""
    q = 1 - (x / HEAD_R[0]) ** 2 - ((y - HEAD_C[1]) / HEAD_R[1]) ** 2
    z = -HEAD_R[2] * math.sqrt(max(q, 0.0))
    p = np.array([x, y, z])
    n = (p - HEAD_C) / HEAD_R ** 2
    n /= np.linalg.norm(n)
    return p + n * lift


def face_disc(cx, cy, rx, ry, seg=24, shape=None):
    """Fan disc on the face. shape(angle)->(dx, dy) overrides the ellipse outline."""
    verts = [on_face(cx, cy, 0.025)]
    for j in range(seg):
        a = 2 * math.pi * j / seg
        dx, dy = shape(a) if shape else (rx * math.cos(a), ry * math.sin(a))
        verts.append(on_face(cx + dx, cy + dy, 0.025))
    faces = [(0, 1 + j, 1 + (j + 1) % seg) for j in range(seg)]
    return np.array(verts), np.array(faces)


# ----------------------------------------------------------------------------- mannequin
def make_mannequin(path: str | Path) -> Path:
    bones: list[Bone] = []
    idx: dict[str, int] = {}

    def bone(name, en, pos, parent, flags=ROT, tail=None, tail_off=None):
        b = Bone(name=name, name_en=en, position=tuple(float(x) for x in pos), parent=idx.get(parent, -1), flags=flags)
        if tail is not None:
            b.flags |= BONE_TAIL_IS_BONE
            b._tail_name = tail  # resolved below
        elif tail_off is not None:
            b.tail_offset = tuple(float(x) for x in tail_off)
        idx[name] = len(bones)
        bones.append(b)
        return b

    adir = np.array([math.cos(math.radians(37)), -math.sin(math.radians(37)), 0.0])
    bone("全ての親", "master", (0, 0, 0), None, MOVE, tail_off=(0, 1.5, 0))
    bone("センター", "center", (0, 8.0, 0), "全ての親", MOVE, tail_off=(0, -1.5, 0))
    bone("グルーブ", "groove", (0, 8.4, 0), "センター", MOVE, tail_off=(0, 1.2, 0))
    bone("下半身", "lower body", (0, 10.6, 0), "グルーブ", ROT, tail_off=(0, -1.4, 0))
    bone("上半身", "upper body", (0, 10.6, 0), "グルーブ", ROT, tail="上半身2")
    bone("上半身2", "upper body2", (0, 12.2, 0), "上半身", ROT, tail="首")
    bone("首", "neck", (0, 14.4, 0), "上半身2", ROT, tail="頭")
    bone("頭", "head", (0, 15.2, 0), "首", ROT, tail_off=(0, 2.6, 0))
    for jp, en, s in (("左", "left", 1.0), ("右", "right", -1.0)):
        d = adir * np.array([s, 1, 1])
        sh = np.array([0.35 * s, 14.1, 0])
        arm = np.array([1.45 * s, 13.75, 0])
        elb = arm + 2.9 * d
        wri = elb + 2.6 * d
        bone(f"{jp}肩", f"shoulder_{en}", sh, "上半身2", ROT, tail=f"{jp}腕")
        bone(f"{jp}腕", f"arm_{en}", arm, f"{jp}肩", ROT, tail=f"{jp}ひじ")
        bone(f"{jp}ひじ", f"elbow_{en}", elb, f"{jp}腕", ROT, tail=f"{jp}手首")
        bone(f"{jp}手首", f"wrist_{en}", wri, f"{jp}ひじ", ROT, tail_off=d * 0.9)
    for jp, en, s in (("左", "left", 1.0), ("右", "right", -1.0)):
        bone(f"{jp}足", f"leg_{en}", (0.95 * s, 10.0, 0), "下半身", ROT, tail=f"{jp}ひざ")
        bone(f"{jp}ひざ", f"knee_{en}", (0.95 * s, 5.45, -0.12), f"{jp}足", ROT, tail=f"{jp}足首")
        bone(f"{jp}足首", f"ankle_{en}", (0.95 * s, 0.95, 0.05), f"{jp}ひざ", ROT, tail=f"{jp}つま先")
        bone(f"{jp}つま先", f"toe_{en}", (0.95 * s, 0.0, -1.45), f"{jp}足首", ROT, tail_off=(0, 0, -0.5))
        ik = bone(f"{jp}足ＩＫ", f"leg IK_{en}", (0.95 * s, 0.95, 0.05), "全ての親", MOVE | BONE_IK, tail_off=(0, 0, 1.3))
        ik.ik_target, ik.ik_loops, ik.ik_limit = idx[f"{jp}足首"], 40, 2.0
        ik.ik_links = [IKLink(idx[f"{jp}ひざ"], (-math.pi, 0.0, 0.0), (-0.008727, 0.0, 0.0)), IKLink(idx[f"{jp}足"])]
        tik = bone(f"{jp}つま先ＩＫ", f"toe IK_{en}", (0.95 * s, 0.0, -1.45), f"{jp}足ＩＫ", MOVE | BONE_IK, tail_off=(0, -1.0, 0))
        tik.ik_target, tik.ik_loops, tik.ik_limit = idx[f"{jp}つま先"], 3, 4.0
        tik.ik_links = [IKLink(idx[f"{jp}足首"])]
    hair_pts = [(0, 17.6, 1.35), (0, 16.4, 2.15), (0, 15.0, 2.45), (0, 13.6, 2.55), (0, 12.3, 2.5)]
    for i in range(4):
        bone(f"髪{i + 1}", f"hair{i + 1}", hair_pts[i], "頭" if i == 0 else f"髪{i}", ROT,
             tail_off=np.subtract(hair_pts[i + 1], hair_pts[i]))
    skirt_top, skirt_mid, skirt_hem = (1.45, 10.55), (2.2, 9.05), (2.95, 7.55)
    for k in range(8):
        a = 2 * math.pi * k / 8
        cs, sn = math.cos(a), math.sin(a)
        p1 = (skirt_top[0] * cs, skirt_top[1], skirt_top[0] * sn)
        p2 = (skirt_mid[0] * cs, skirt_mid[1], skirt_mid[0] * sn)
        p3 = (skirt_hem[0] * cs, skirt_hem[1], skirt_hem[0] * sn)
        bone(f"スカート{k}_1", f"skirt{k}_1", p1, "下半身", ROT, tail_off=np.subtract(p2, p1))
        bone(f"スカート{k}_2", f"skirt{k}_2", p2, f"スカート{k}_1", ROT, tail_off=np.subtract(p3, p2))
    for b in bones:
        if hasattr(b, "_tail_name"):
            b.tail_bone = idx[b._tail_name]
            del b._tail_name

    P = {b.name: np.array(b.position) for b in bones}
    mb = MeshBuilder()

    def rigid(mat, verts, faces, bname):
        n = len(verts)
        mb.add(mat, verts, faces, [(idx[bname],)] * n, [(1.0,)] * n)

    def blended_tube(mat, a_name, b_name, ra, rb, parent_name=None, child_name=None, end=None, seg=14, rings=6, squash=(1, 1)):
        a = P[a_name]
        b = end if end is not None else P[b_name]
        v, f, t = tube(a, b, ra, rb, seg=seg, rings=rings, squash=squash)
        bn, wt = [], []
        for ti in t:
            if child_name and ti > 0.85:
                w = 1.0 - 0.5 * (ti - 0.85) / 0.15
                bn.append((idx[a_name], idx[child_name]))
                wt.append((w, 1 - w))
            elif parent_name and ti < 0.15:
                w = 0.5 + 0.5 * ti / 0.15
                bn.append((idx[a_name], idx[parent_name]))
                wt.append((w, 1 - w))
            else:
                bn.append((idx[a_name],))
                wt.append((1.0,))
        mb.add(mat, v, f, bn, wt)

    # head, hair, face
    v, f = ellipsoid(HEAD_C, HEAD_R, seg=28, rings=18)
    rigid("skin", v, f, "頭")
    v, f = ellipsoid(HEAD_C + [0, 0.12, 0.06], HEAD_R * [1.07, 1.06, 1.08], seg=28, rings=18)
    cent = v[f].mean(axis=1)
    keep = ~((cent[:, 2] < -0.25) & (cent[:, 1] < HEAD_C[1] + 0.95)) & ~((cent[:, 1] < HEAD_C[1] - 0.3) & (cent[:, 2] < 0.6))
    rigid("hair", v, f[keep], "頭")
    for s in (1, -1):  # side locks
        v, f, _ = tube((1.55 * s, 17.3, -0.35), (1.62 * s, 15.6, -0.55), 0.38, 0.18, seg=10, rings=4)
        rigid("hair", v, f, "頭")
    v, f = ellipsoid(P["髪1"] + [0, 0.05, -0.1], (0.5, 0.5, 0.45), seg=14, rings=8)
    rigid("gold", v, f, "頭")
    hp = [P[f"髪{i}"] for i in range(1, 5)] + [np.array(hair_pts[4])]
    radii = [0.55, 0.5, 0.42, 0.3, 0.12]
    for i in range(4):
        blended_tube("hair", f"髪{i + 1}", None, radii[i], radii[i + 1], parent_name=f"髪{i}" if i else None,
                     child_name=f"髪{i + 2}" if i < 3 else None, end=hp[i + 1], seg=12, rings=5)
    for s in (1, -1):
        v, f = face_disc(0.58 * s, 16.85, 0.17, 0.25)
        rigid("ink", v, f, "頭")
        v, f = face_disc(0.98 * s, 16.38, 0.26, 0.15)
        rigid("cheek", v, f, "頭")
    v, f = face_disc(0.0, 16.2, 0.28, 0.035)
    rigid("mouth", v, f, "頭")

    # torso
    blended_tube("skin", "首", "頭", 0.42, 0.4, seg=12, rings=3)
    blended_tube("indigo", "上半身2", "首", 1.32, 1.05, parent_name="上半身", seg=20, rings=6, squash=(1.0, 0.68))
    blended_tube("indigo", "上半身", "上半身2", 1.05, 1.32, child_name="上半身2", seg=20, rings=5, squash=(1.0, 0.7))
    v, f, _ = tube((0, 10.85, 0), (0, 11.55, 0), 1.16, 1.16, seg=20, rings=1, squash=(1.0, 0.72))
    rigid("gold", v, f, "上半身")
    v, f = ellipsoid((0, 10.05, 0), (1.25, 0.85, 0.88))
    rigid("indigo", v, f, "下半身")
    for jp in ("左", "右"):
        v, f = ellipsoid(P[f"{jp}腕"], (0.5, 0.5, 0.5), seg=14, rings=8)
        rigid("indigo", v, f, f"{jp}腕")
        blended_tube("indigo", f"{jp}腕", f"{jp}ひじ", 0.44, 0.36, seg=12, rings=4)
        v, f = ellipsoid(P[f"{jp}ひじ"], (0.36, 0.36, 0.36), seg=12, rings=8)
        rigid("skin", v, f, f"{jp}ひじ")
        blended_tube("skin", f"{jp}ひじ", f"{jp}手首", 0.34, 0.26, seg=12, rings=4)
        d = (P[f"{jp}手首"] - P[f"{jp}ひじ"]) / np.linalg.norm(P[f"{jp}手首"] - P[f"{jp}ひじ"])
        v, f, _ = tube(P[f"{jp}手首"] + d * 0.05, P[f"{jp}手首"] + d * 0.85, 0.3, 0.22, seg=10, rings=3, squash=(1.0, 0.55))
        rigid("skin", v, f, f"{jp}手首")
        v, f = ellipsoid(P[f"{jp}足"] + [0, -0.1, 0], (0.6, 0.6, 0.6), seg=14, rings=8)
        rigid("indigo", v, f, f"{jp}足")
        blended_tube("skin", f"{jp}足", f"{jp}ひざ", 0.58, 0.43, seg=14, rings=5)
        v, f = ellipsoid(P[f"{jp}ひざ"], (0.43, 0.43, 0.43), seg=12, rings=8)
        rigid("sock", v, f, f"{jp}ひざ")
        blended_tube("sock", f"{jp}ひざ", f"{jp}足首", 0.41, 0.3, seg=12, rings=5)
        a, t = P[f"{jp}足首"], P[f"{jp}つま先"]
        v, f = ellipsoid((a + t) / 2 + [0, -0.18, -0.05], (0.42, 0.42, 1.05), seg=14, rings=8)
        rigid("shoe", v, f, f"{jp}足首")

    # skirt: 5 rings x 32 around, weights follow the chain bones
    seg = 32
    rings = [(1.42, 10.62), (1.8, 9.85), (2.2, 9.05), (2.6, 8.3), (2.95, 7.55)]
    sv, sb, sw = [], [], []
    for ri, (r, y) in enumerate(rings):
        for j in range(seg):
            a = 2 * math.pi * j / seg
            sv.append((r * math.cos(a), y, r * math.sin(a)))
            pos = a / (2 * math.pi / 8)
            k0 = int(math.floor(pos)) % 8
            k1 = (k0 + 1) % 8
            w1 = pos - math.floor(pos)
            if ri == 0:
                sb.append((idx["下半身"],))
                sw.append((1.0,))
            else:
                lvl = "_1" if ri <= 2 else "_2"
                sb.append((idx[f"スカート{k0}{lvl}"], idx[f"スカート{k1}{lvl}"]))
                sw.append((1 - w1, w1))
    sf = []
    for ri in range(len(rings) - 1):
        for j in range(seg):
            p0 = ri * seg + j
            p1 = ri * seg + (j + 1) % seg
            sf += [(p0, p0 + seg, p1), (p1, p0 + seg, p1 + seg)]
    mb.add("vermilion", sv, sf, sb, sw)

    # ---------------------------------------------------------------- assemble
    model = PmxModel(name="おどるマネキン", name_en="odoru mannequin",
                     comment="odoru-mcp demo mannequin. Generated by code; CC0 1.0 (public domain dedication). "
                             "Free for any use including AI-related use, video, modification and redistribution.",
                     comment_en="odoru-mcp demo mannequin, CC0 1.0.")
    model.bones = bones
    all_v: list[Vertex] = []
    all_f: list[np.ndarray] = []
    order = ["skin", "indigo", "gold", "vermilion", "sock", "shoe", "hair", "ink", "cheek", "mouth"]
    mat_vertex_ranges: dict[str, list[tuple[int, int]]] = {}
    for mat in order:
        if mat not in mb.parts:
            continue
        nf = 0
        for verts, faces, bns, wts in mb.parts[mat]:
            base = len(all_v)
            normals = _vertex_normals(verts, faces)
            for i, p in enumerate(verts):
                bt, wt = bns[i], wts[i]
                if len(bt) == 2 and wt[0] >= 0.999:
                    bt, wt = (bt[0],), (1.0,)
                all_v.append(Vertex(position=tuple(p), normal=tuple(normals[i]), uv=(0.0, 0.0), bones=bt, weights=wt))
            all_f.append(faces[:, ::-1] + base)
            nf += len(faces)
            mat_vertex_ranges.setdefault(mat, []).append((base, base + len(verts)))
        col = PALETTE[mat]
        flags = 0x01 | 0x02 | 0x04 | 0x08 | (0x10 if mat not in ("ink", "cheek", "mouth") else 0)
        model.materials.append(Material(name=mat, name_en=mat, diffuse=(*col, 0.85 if mat == "cheek" else 1.0),
                                        ambient=tuple(c * 0.5 for c in col), flags=flags, edge_size=1.0,
                                        shared_toon=1, toon=1, face_count=nf * 3))
    model.vertices = all_v
    model.faces = np.concatenate(all_f)

    # ---------------------------------------------------------------- morphs
    mouth_range = mat_vertex_ranges["mouth"][0]
    eye_ranges = mat_vertex_ranges["ink"]
    mouth_ids = list(range(*mouth_range))

    def disc_offsets(ids, cx, cy, base_rx, base_ry, shape):
        offs = []
        n = len(ids) - 1
        for k, vi in enumerate(ids):
            base = np.array(all_v[vi].position)
            if k == 0:
                dx, dy = shape(None)
            else:
                a = 2 * math.pi * (k - 1) / n
                dx, dy = shape(a)
            tgt = on_face(cx + dx, cy + dy, 0.025)
            off = tgt - base
            if np.linalg.norm(off) > 1e-5:
                offs.append((vi, tuple(off)))
        return offs

    def ell(rx, ry, dy=0.0, curve=0.0):
        def f(a):
            if a is None:
                return 0.0, dy
            x = rx * math.cos(a)
            return x, dy + ry * math.sin(a) + curve * (x / max(rx, 1e-6)) ** 2
        return f

    vowels = {"あ": (0.30, 0.30, -0.06), "い": (0.36, 0.09, 0.0), "う": (0.15, 0.16, -0.02),
              "え": (0.30, 0.18, -0.03), "お": (0.20, 0.26, -0.05)}
    for name, (rx, ry, dy) in vowels.items():
        model.morphs.append(Morph(name=name, name_en={"あ": "a", "い": "i", "う": "u", "え": "e", "お": "o"}[name], panel=3,
                                  vertex_offsets=disc_offsets(mouth_ids, 0.0, 16.2, 0.28, 0.035, ell(rx, ry, dy))))
    model.morphs.append(Morph(name="にっこり", name_en="smile mouth", panel=3,
                              vertex_offsets=disc_offsets(mouth_ids, 0.0, 16.2, 0.28, 0.035, ell(0.3, 0.05, 0.0, 0.09))))
    blink_offs, smile_offs = [], []
    for (a, b), s in zip(eye_ranges[:2], (1, -1)):
        ids = list(range(a, b))
        blink_offs += disc_offsets(ids, 0.58 * s, 16.85, 0.17, 0.25, ell(0.19, 0.025, -0.1))
        smile_offs += disc_offsets(ids, 0.58 * s, 16.85, 0.17, 0.25,
                                   lambda a_, s=s: (0.0, -0.02) if a_ is None else (0.2 * math.cos(a_), 0.03 * math.sin(a_) + 0.1 - 0.16 * math.cos(a_) ** 2))
    model.morphs.append(Morph(name="まばたき", name_en="blink", panel=2, vertex_offsets=blink_offs))
    model.morphs.append(Morph(name="笑い", name_en="smile eyes", panel=2, vertex_offsets=smile_offs))

    # ---------------------------------------------------------------- physics
    rbs: list[RigidBody] = []
    rb_idx: dict[str, int] = {}

    def rb(name, bname, shape, size, pos, group, mask, mode, rot=(0, 0, 0), mass=1.0, ld=0.5, ad=0.5):
        rb_idx[name] = len(rbs)
        rbs.append(RigidBody(name=name, name_en=name, bone=idx[bname], group=group, mask=mask, shape=shape,
                             size=tuple(size), position=tuple(float(x) for x in pos), rotation=tuple(rot),
                             mass=mass, linear_damping=ld, angular_damping=ad, friction=0.5, mode=mode))

    BODY_MASK = 0xFFFF & ~(1 << 0)  # body does not collide with body
    HAIR_MASK = 0xFFFF & ~(1 << 1) & ~(1 << 2)  # hair: only with body
    SKIRT_MASK = 0xFFFF & ~(1 << 1) & ~(1 << 2)
    rb("頭", "頭", 0, (1.75, 0, 0), HEAD_C, 0, BODY_MASK, 0)
    rb("上半身2", "上半身2", 2, (1.2, 1.4, 0), (0, 13.1, 0), 0, BODY_MASK, 0)
    rb("上半身", "上半身", 2, (1.0, 0.6, 0), (0, 11.2, 0), 0, BODY_MASK, 0)
    rb("下半身", "下半身", 0, (1.25, 0, 0), (0, 10.05, 0), 0, BODY_MASK, 0)
    for jp, s in (("左", 1), ("右", -1)):
        mid = (P[f"{jp}足"] + P[f"{jp}ひざ"]) / 2
        rb(f"{jp}足", f"{jp}足", 2, (0.62, 3.4, 0), mid, 0, BODY_MASK, 0)
        amid = (P[f"{jp}腕"] + P[f"{jp}ひじ"]) / 2
        rb(f"{jp}腕", f"{jp}腕", 2, (0.45, 2.0, 0), amid, 0, BODY_MASK, 0, rot=(0, 0, s * math.radians(53)))
    for i in range(4):
        mid = (hp[i] + hp[i + 1]) / 2
        rb(f"髪{i + 1}", f"髪{i + 1}", 0, (0.42 - 0.06 * i, 0, 0), mid, 1, HAIR_MASK, 1, mass=0.5, ld=0.6, ad=0.85)
    for k in range(8):
        for lvl, (pa, pb) in (("_1", (f"スカート{k}_1", f"スカート{k}_2")), ("_2", (f"スカート{k}_2", None))):
            a = P[pa]
            b = P[pb] if pb else a + np.array(bones[idx[pa]].tail_offset)
            rb(f"スカート{k}{lvl}", pa, 0, (0.42,), (a + b) / 2, 2, SKIRT_MASK, 1, mass=0.3, ld=0.7, ad=0.9)
    for r in rbs:
        if len(r.size) == 1:
            r.size = (r.size[0], 0.0, 0.0)
    model.rigid_bodies = rbs

    joints: list[Joint] = []

    def joint(name, a, b, pos, rot_lim, spring=(0, 0, 0)):
        joints.append(Joint(name=name, name_en=name, rigid_a=rb_idx[a], rigid_b=rb_idx[b],
                            position=tuple(float(x) for x in pos),
                            rot_min=tuple(-math.radians(x) for x in rot_lim), rot_max=tuple(math.radians(x) for x in rot_lim),
                            spring_rot=spring))

    joint("髪1", "頭", "髪1", hp[0], (25, 8, 20), (40, 40, 40))
    for i in range(1, 4):
        joint(f"髪{i + 1}", f"髪{i}", f"髪{i + 1}", hp[i], (30, 8, 25), (20, 20, 20))
    for k in range(8):
        joint(f"スカート{k}_1", "下半身", f"スカート{k}_1", P[f"スカート{k}_1"], (25, 4, 25), (30, 30, 30))
        joint(f"スカート{k}_2", f"スカート{k}_1", f"スカート{k}_2", P[f"スカート{k}_2"], (20, 4, 20), (20, 20, 20))
    model.joints = joints

    # ---------------------------------------------------------------- display frames
    model.frames = [
        DisplayFrame("Root", "Root", 1, [(0, idx["全ての親"])]),
        DisplayFrame("表情", "Exp", 1, [(1, i) for i in range(len(model.morphs))]),
        DisplayFrame("センター", "Center", 0, [(0, idx["センター"]), (0, idx["グルーブ"])]),
        DisplayFrame("体", "Body", 0, [(0, idx[n]) for n in ("上半身", "上半身2", "首", "頭", "下半身")]),
        DisplayFrame("腕", "Arms", 0, [(0, idx[f"{jp}{n}"]) for jp in ("左", "右") for n in ("肩", "腕", "ひじ", "手首")]),
        DisplayFrame("足", "Legs", 0, [(0, idx[f"{jp}{n}"]) for jp in ("左", "右") for n in ("足", "ひざ", "足首", "足ＩＫ", "つま先ＩＫ")]),
        DisplayFrame("髪・スカート", "Physics", 0, [(0, i) for i, b in enumerate(bones) if b.name.startswith(("髪", "スカート"))]),
    ]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_pmx(model, path)
    (path.parent / "readme_mannequin.txt").write_text(
        "odoru mannequin (おどるマネキン)\n\nGenerated by odoru-mcp (demo_assets.make_mannequin).\n"
        "License: CC0 1.0 Universal. No restrictions: AI-related use, video posting, modification,\n"
        "redistribution and commercial use are all allowed. Credit is appreciated but not required.\n",
        encoding="utf-8",
    )
    return path


def _vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    n = np.zeros_like(verts)
    if len(faces):
        # faces are wound clockwise-from-outside (MMD/DirectX convention), so the RH cross product points in
        fn = -np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
        for k in range(3):
            np.add.at(n, faces[:, k], fn)
    c = verts.mean(axis=0)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    fallback = verts - c
    n = np.where(ln > 1e-9, n / np.maximum(ln, 1e-12), fallback / np.maximum(np.linalg.norm(fallback, axis=1, keepdims=True), 1e-9))
    return n


# ----------------------------------------------------------------------------- song
SR = 44100
BPM = 128.0
BEAT = 60.0 / BPM

FORMANTS = {  # F1, F2, F3 (Hz) for a mid-range synthetic singer
    "a": (780, 1300, 2600), "i": (320, 2350, 3000), "u": (360, 1450, 2500),
    "e": (520, 1950, 2700), "o": (520, 900, 2500),
}


def _resonator(x, f, bw, sr=SR):
    r = math.exp(-math.pi * bw / sr)
    a1, a2 = -2 * r * math.cos(2 * math.pi * f / sr), r * r
    g = 1 - r
    from scipy.signal import lfilter

    return lfilter([g], [1, a1, a2], x)


def _sing(vowel: str, f0: float, dur: float, amp: float = 0.5) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n) / SR
    vib = 1 + 0.012 * np.sin(2 * math.pi * 5.5 * t) * np.clip(t / 0.15, 0, 1)
    phase = np.cumsum(2 * math.pi * f0 * vib / SR)
    src = np.zeros(n)
    for h in range(1, int(4000 / f0)):
        src += np.sin(h * phase) / h ** 1.2
    src += 0.02 * np.random.default_rng(int(f0)).standard_normal(n)
    F1, F2, F3 = FORMANTS[vowel]
    y = _resonator(src, F1, 90) + 0.8 * _resonator(src, F2, 120) + 0.35 * _resonator(src, F3, 180)
    env = np.minimum(1, t / 0.03) * np.minimum(1, (dur - t) / 0.06).clip(0)
    y = y * env
    return amp * y / (np.abs(y).max() + 1e-9)


def _kick():
    t = np.arange(int(0.35 * SR)) / SR
    f = 45 + 90 * np.exp(-t * 30)
    return np.sin(2 * math.pi * np.cumsum(f) / SR) * np.exp(-t * 9)


def _noise_hit(dur, decay, hp=True, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur * SR)) / SR
    x = rng.standard_normal(len(t))
    if hp:
        x = np.diff(x, prepend=0)
    return x * np.exp(-t * decay)


def _saw(f, dur, detune=0.0):
    t = np.arange(int(dur * SR)) / SR
    out = np.zeros_like(t)
    for d in (-detune, 0.0, detune):
        out += 2 * ((t * f * (1 + d)) % 1.0) - 1
    return out / 3


def _lowpass(x, cutoff):
    a = math.exp(-2 * math.pi * cutoff / SR)
    from scipy.signal import lfilter

    return lfilter([1 - a], [1, -a], x)


def make_song(path: str | Path, stem_path: str | Path | None = None) -> Path:
    bars = 8
    total = bars * 4 * BEAT + 0.5
    n = int(total * SR)
    L = np.zeros(n)
    R = np.zeros(n)
    vox = np.zeros(n)

    def put(buf, x, t, gain=1.0):
        i = int(t * SR)
        j = min(n, i + len(x))
        if i < n:
            buf[i:j] += gain * x[: j - i]

    kick, snare, hat = _kick(), _noise_hit(0.25, 18, seed=1), _noise_hit(0.06, 60, seed=2)
    chords = [(65.41 * 2 ** (5 / 12), [0, 4, 7]), (65.41 * 2 ** (7 / 12), [0, 4, 7]),
              (65.41 * 2 ** (4 / 12), [0, 3, 7]), (65.41 * 2 ** (9 / 12), [0, 3, 7])]  # F G Em Am
    for bar in range(bars):
        t0 = bar * 4 * BEAT
        root, tri = chords[bar % 4]
        drop = bar >= 4
        build = 2 <= bar < 4
        pad_gain = 0.07 if not drop else 0.13
        for k, iv in enumerate(tri):
            f = root * 4 * 2 ** (iv / 12)
            x = _lowpass(_saw(f, 4 * BEAT, 0.004), 1800 if drop else 900) * pad_gain
            env = np.minimum(1, np.arange(len(x)) / (0.05 * SR))
            put(L, x * env, t0, 1.0 if k != 1 else 0.3)
            put(R, x * env, t0, 0.3 if k != 1 else 1.0)
        for b in range(4):
            tb = t0 + b * BEAT
            if drop or (build and bar == 3) or (b in (0, 2) and bar in (0, 1, 2)):
                put(L, kick, tb, 1.0 if drop else 0.6)
                put(R, kick, tb, 1.0 if drop else 0.6)
            if drop and b in (1, 3):
                put(L, snare, tb, 0.35)
                put(R, snare, tb, 0.35)
            for h in (0, 0.5):
                g = 0.09 if drop else 0.06
                put(L, hat, tb + h * BEAT, g)
                put(R, hat, tb + h * BEAT, g * 0.8)
            if drop:
                bass = _lowpass(_saw(root, BEAT * 0.45, 0.0), 400) * 0.5
                for h in (0.0, 0.5):
                    put(L, bass, tb + h * BEAT)
                    put(R, bass, tb + h * BEAT)
        if bar == 3:  # snare roll + riser into the drop
            for k in range(8):
                put(L, snare, t0 + 2 * BEAT + k * BEAT / 4, 0.1 + 0.03 * k)
                put(R, snare, t0 + 2 * BEAT + k * BEAT / 4, 0.1 + 0.03 * k)
    # vocals: "o-do-ru o-do-ru mi-n-na-de o-do-ru" in bars 2-3 and 6-7
    C5 = 261.63
    melody = [("o", 0, 0.5), ("o", 2, 0.5), ("u", 4, 1.0), ("o", 4, 0.5), ("o", 2, 0.5), ("u", 0, 1.0),
              ("i", 5, 0.5), ("u", 4, 0.5), ("a", 2, 0.5), ("e", 0, 0.5), ("o", 2, 0.5), ("o", 4, 0.5), ("u", 7, 1.0)]
    for start_bar in (2, 6):
        t = start_bar * 4 * BEAT
        for vowel, semis, beats in melody:
            f0 = C5 * 2 ** (semis / 12) * 0.75
            dur = beats * BEAT * 0.92
            put(vox, _sing(vowel, f0, dur, 0.5), t)
            t += beats * BEAT
    mix_l = L + vox * 0.5
    mix_r = R + vox * 0.5
    peak = max(np.abs(mix_l).max(), np.abs(mix_r).max())
    mix = np.stack([mix_l, mix_r], 1) / peak * 0.89
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_wav(path, mix)
    if stem_path:
        _write_wav(Path(stem_path), np.stack([vox, vox], 1) / (np.abs(vox).max() + 1e-9) * 0.8)
    return path


def _write_wav(path: Path, x: np.ndarray):
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


__all__ = ["make_mannequin", "make_song"]
