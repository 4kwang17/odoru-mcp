"""SMPL (24 joints, T-pose, right-handed) -> MMD standard bones (A-pose, left-handed).

Method: world-rotation matching. For every driven MMD bone b with source SMPL
joint s, W_mmd(b) = mirror(W_smpl(s)) * C_b, where mirror() converts SMPL's
right-handed frame to MMD's left-handed one (z -> -z) and C_b is the rest-pose
correction (only non-identity for the arm chain: it rotates the model's A-pose
arm onto the T-pose direction). Locals follow from the MMD hierarchy, so
missing optional bones (上半身2, グルーブ, 腰, 肩) are simply skipped. Root
translation is scaled by the leg-length ratio, then foot IK keys are derived
from forward kinematics on the model's own bone lengths.
"""

from __future__ import annotations

import numpy as np

from . import quat, smpl
from .motion import BoneMotion
from .rig import Rig

MIRROR_Q = np.array([-1.0, -1.0, 1.0, 1.0])
MIRROR_V = np.array([1.0, 1.0, -1.0])


def _arm_chain(side: str) -> list[tuple[str, str, str | None]]:
    s = "l" if side == "L" else "r"
    return [
        (f"arm_{side}", f"{s}_shoulder", f"elbow_{side}"),
        (f"elbow_{side}", f"{s}_elbow", f"wrist_{side}"),
        (f"wrist_{side}", f"{s}_wrist", f"middle1_{side}"),
    ]


def mapping(rig: Rig) -> list[tuple[str, int, np.ndarray]]:
    """(mmd role, smpl joint index, correction quaternion) for every driven bone the rig has."""
    J = smpl.J
    out: list[tuple[str, int, np.ndarray]] = []
    ident = quat.IDENTITY.copy()
    out.append(("lower", J["pelvis"], ident))
    if "upper2" in rig.roles:
        out.append(("upper", J["spine1"], ident))
        out.append(("upper2", J["spine3"], ident))
    else:
        out.append(("upper", J["spine3"], ident))
    out.append(("neck", J["neck"], ident))
    out.append(("head", J["head"], ident))
    for side in "LR":
        s = "l" if side == "L" else "r"
        sign = 1.0 if side == "L" else -1.0
        out.append((f"shoulder_{side}", J[f"{s}_collar"], ident))
        prev_c = ident
        for role, joint, child in _arm_chain(side):
            d = rig.bone_dir(role, child)
            c = quat.between(d, np.array([sign, 0.0, 0.0])) if d is not None else prev_c
            out.append((role, J[joint], c))
            prev_c = c
        out.append((f"leg_{side}", J[f"{s}_hip"], ident))
        out.append((f"knee_{side}", J[f"{s}_knee"], ident))
        out.append((f"ankle_{side}", J[f"{s}_ankle"], ident))
    return [(r, j, c) for r, j, c in out if r in rig.roles]


def retarget(local_rot: np.ndarray, trans: np.ndarray, rig: Rig, fps: float = 30.0) -> BoneMotion:
    """SMPL local rotations (N,24,4) + root translation (N,3, metres) -> BoneMotion for this rig."""
    n = local_rot.shape[0]
    wp, wr = smpl.fk(local_rot, trans)
    wr_m = wr * MIRROR_Q  # to MMD handedness
    maps = mapping(rig)
    world: dict[int, np.ndarray] = {}
    for role, joint, c in maps:
        world[rig.roles[role]] = quat.mul(wr_m[:, joint], np.broadcast_to(c, (n, 4)))

    bm = BoneMotion(n=n, fps=fps)
    eff: dict[int, np.ndarray] = {}
    ident = np.tile(quat.IDENTITY, (n, 1))
    for i in rig.order:
        p = int(rig.parents[i])
        parent_w = eff.get(p, ident) if p >= 0 else ident
        if i in world:
            bm.rot[rig.names[i]] = quat.normalize(quat.mul(quat.conj(parent_w), world[i]))
            eff[i] = world[i]
        else:
            eff[i] = parent_w

    # root translation, scaled by leg length; floor from the motion's own ankle heights
    k = rig.leg_length() / smpl.LEG
    ankle_y = np.minimum(wp[:, smpl.J["l_ankle"], 1], wp[:, smpl.J["r_ankle"], 1])
    floor_ankle = float(np.percentile(ankle_y, 5))
    stand = floor_ankle + (smpl.STAND_PELVIS - smpl.ANKLE_HEIGHT)
    delta = trans - np.array([trans[0, 0], stand, trans[0, 2]])
    delta_m = delta * MIRROR_V * k
    croot = rig.name("center") or rig.name("root")
    if croot:
        p = int(rig.parents[rig.roles.get("center", rig.roles.get("root"))])
        if p >= 0 and p in world:
            delta_m = quat.rotate(quat.conj(world[p]), delta_m)
        bm.pos[croot] = delta_m
    leg_ik_from_fk(bm, rig)
    return bm


def leg_ik_from_fk(bm: BoneMotion, rig: Rig) -> None:
    """Key 足ＩＫ/つま先ＩＫ so the IK solve reproduces the FK leg pose."""
    for side in "LR":
        ik = rig.idx(f"legik_{side}")
        ankle = rig.idx(f"ankle_{side}")
        if ik is None or ankle is None:
            continue
        toe = rig.idx(f"toe_{side}")
        toeik = rig.idx(f"toeik_{side}")
        only = {ankle, ik} | ({toe} if toe is not None else set())
        p = int(rig.parents[ik])
        if p >= 0:
            only.add(p)
        wp, wr = rig.fk(bm.rot, bm.pos, bm.n, only=only)
        target = wp[:, ankle]
        foot_rot = wr[:, ankle]
        if p >= 0:
            Wp, Pp, rel = wr[:, p], wp[:, p], rig.rest[ik] - rig.rest[p]
        else:
            Wp, Pp, rel = np.tile(quat.IDENTITY, (bm.n, 1)), np.zeros((bm.n, 3)), rig.rest[ik]
        name = rig.names[ik]
        bm.rot[name] = quat.normalize(quat.mul(quat.conj(Wp), foot_rot))
        bm.pos[name] = quat.rotate(quat.conj(Wp), target - Pp) - rel
        if toeik is not None and toe is not None:
            tp = int(rig.parents[toeik])
            if tp == ik:
                Wt, Pt, relt = foot_rot, target, rig.rest[toeik] - rig.rest[ik]
            elif tp >= 0:
                wp2, wr2 = rig.fk(bm.rot, bm.pos, bm.n, only={tp})
                Wt, Pt, relt = wr2[:, tp], wp2[:, tp], rig.rest[toeik] - rig.rest[tp]
            else:
                Wt, Pt, relt = np.tile(quat.IDENTITY, (bm.n, 1)), np.zeros((bm.n, 3)), rig.rest[toeik]
            bm.pos[rig.names[toeik]] = quat.rotate(quat.conj(Wt), wp[:, toe] - Pt) - relt
            bm.rot[rig.names[toeik]] = np.tile(quat.IDENTITY, (bm.n, 1))
