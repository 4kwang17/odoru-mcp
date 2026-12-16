"""Motion-side fix-up presets applied before rendering (each switchable).

* ground_feet   - detect foot contacts on 足ＩＫ, pin them to the floor (floor
                  height = the IK bone's rest height, i.e. from the model),
                  keep soles flat while planted, forbid floor penetration and
                  lower センター when a pinned foot would be out of reach.
* clamp_limbs   - clipping mitigation: keep upper arms out of the torso/skirt
                  volume and keep the feet from crossing (thighs pinching the
                  skirt); only a foot in the air is pushed, a planted foot is
                  never slid.
Physics-side presets (substeps, solver iterations, warm-up pre-roll, collider
inflation) live in the Blender job (blender/job.py) and are switched through
the same ``fixups`` dict.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import (binary_closing, binary_opening, distance_transform_edt, gaussian_filter1d,
                           maximum_filter1d)

from . import quat
from .motion import BoneMotion
from .rig import Rig

DEFAULT_FIXUPS = {
    "foot_grounding": True,
    "clamp_limbs": True,
    "physics_substeps": True,
    "physics_warmup": True,
    "inflate_colliders": True,
}


def _segments(mask: np.ndarray) -> list[tuple[int, int]]:
    segs = []
    i = 0
    n = len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            segs.append((i, j))
            i = j + 1
        else:
            i += 1
    return segs


def _ik_world(bm: BoneMotion, rig: Rig, ik: int):
    p = int(rig.parents[ik])
    wp, wr = rig.fk(bm.rot, bm.pos, bm.n, only={ik})
    if p >= 0:
        return wp[:, ik], wr[:, ik], wp[:, p], wr[:, p], rig.rest[ik] - rig.rest[p]
    ident = np.tile(quat.IDENTITY, (bm.n, 1))
    return wp[:, ik], wr[:, ik], np.zeros((bm.n, 3)), ident, rig.rest[ik]


def ground_feet(
    bm: BoneMotion,
    rig: Rig,
    height_tol: float = 0.05,
    speed_tol: float = 0.006,
    blend: int = 3,
    flat_soles: bool = True,
    lower_center: bool = True,
) -> dict:
    """Pin 足ＩＫ during contacts. Tolerances are fractions of the model's leg length (per frame for speed)."""
    L = rig.leg_length()
    stats = {"contact_ratio": {}, "max_slide_removed": {}, "max_penetration_fixed": {}}
    pinned_world: dict[str, np.ndarray] = {}
    for side in "LR":
        ik = rig.idx(f"legik_{side}")
        if ik is None:
            continue
        name = rig.names[ik]
        if name not in bm.pos and name not in bm.rot:
            continue
        P, R, Pp, Wp, rel = _ik_world(bm, rig, ik)
        floor_y = rig.rest[ik][1]
        h = P[:, 1] - floor_y
        v = np.zeros(bm.n)
        v[1:] = np.linalg.norm(np.diff(P[:, [0, 2]], axis=0), axis=1)
        contact = (h < height_tol * L) & (v < speed_tol * L)
        padded = np.pad(contact, 3, mode="edge")  # morphology must not erode contacts at clip edges
        contact = binary_opening(binary_closing(padded, np.ones(3)), np.ones(3))[3:-3]
        newP = P.copy()
        newP[:, 1] = np.maximum(newP[:, 1], floor_y)
        stats["max_penetration_fixed"][side] = float(max(0.0, (floor_y - P[:, 1]).max()))
        weight = np.zeros(bm.n)
        slide = 0.0
        for a, b in _segments(contact):
            pin = np.median(P[a : b + 1][:, [0, 2]], axis=0)
            slide = max(slide, float(np.linalg.norm(P[a : b + 1][:, [0, 2]] - pin, axis=1).max()))
            newP[a : b + 1, 0] = pin[0]
            newP[a : b + 1, 2] = pin[1]
            newP[a : b + 1, 1] = floor_y
            weight[a : b + 1] = 1.0
            for k in range(1, blend + 1):
                w = 1.0 - k / (blend + 1)
                for f, src in ((a - k, a), (b + k, b)):
                    if 0 <= f < bm.n and not contact[f]:
                        newP[f, [0, 2]] = (1 - w) * P[f, [0, 2]] + w * newP[src, [0, 2]]
                        newP[f, 1] = max(floor_y, (1 - w) * P[f, 1] + w * floor_y)
                        weight[f] = max(weight[f], w)
        stats["contact_ratio"][side] = float(contact.mean())
        stats["max_slide_removed"][side] = slide
        bm.pos[name] = quat.rotate(quat.conj(Wp), newP - Pp) - rel
        if flat_soles:
            flat = quat.yaw_only(R)
            Rn = quat.slerp(R, flat, weight)
            bm.rot[name] = quat.normalize(quat.mul(quat.conj(Wp), Rn))
        pinned_world[side] = newP
    if lower_center and pinned_world:
        center = rig.name("center")
        if center:
            need = np.zeros(bm.n)
            idx = {s: rig.idx(f"leg_{s}") for s in pinned_world}
            only = {i for i in idx.values() if i is not None}
            if only:
                wp, _ = rig.fk(bm.rot, bm.pos, bm.n, only=only)
                for s, P in pinned_world.items():
                    if idx[s] is None:
                        continue
                    ankle = P + (rig.rest[rig.idx(f"ankle_{s}")] - rig.rest[rig.idx(f"legik_{s}")])
                    vec = wp[:, idx[s]] - ankle
                    r2 = vec[:, 0] ** 2 + vec[:, 2] ** 2
                    vy_max = np.sqrt(np.maximum((0.985 * L) ** 2 - r2, 0.0))
                    need = np.maximum(need, vec[:, 1] - vy_max)
                need = gaussian_filter1d(maximum_filter1d(need, 5), 1.5)
                if need.max() > 1e-4:
                    pos = bm.get_pos(center).copy()
                    pos[:, 1] -= need
                    bm.pos[center] = pos
                stats["center_lowered_max"] = float(need.max())
    return stats


def clamp_limbs(bm: BoneMotion, rig: Rig, arm_min_out_deg: float = 12.0, min_feet_gap: float = 0.55,
                planted_tol: float = 0.05, ramp: int = 3) -> dict:
    """Keep the upper arms out of the torso and keep feet from crossing.

    min_feet_gap is a fraction of the model's rest distance between the ankles. Only a foot in the air is pushed
    sideways: a foot within planted_tol x leg length of the floor stays where it is (moving it would make it skate;
    a crossed stance on the floor is left as danced). The push fades in over `ramp` frames after take-off and
    out before landing.
    """
    stats = {"arm_frames_clamped": {}, "feet_frames_clamped": 0, "feet_frames_crossed_on_floor": 0}
    body = rig.idx("upper2") if rig.idx("upper2") is not None else rig.idx("upper")
    sin_m = np.sin(np.radians(arm_min_out_deg))
    for side in "LR":
        arm = rig.idx(f"arm_{side}")
        if arm is None or body is None or rig.names[arm] not in bm.rot:
            continue
        sign = 1.0 if side == "L" else -1.0
        d0 = rig.bone_dir(f"arm_{side}", f"elbow_{side}")
        p = int(rig.parents[arm])
        wp, wr = rig.fk(bm.rot, bm.pos, bm.n, only={arm, body, p})
        Wb = wr[:, body]
        Wa = wr[:, arm]
        d = quat.rotate(Wa, np.broadcast_to(d0, (bm.n, 3)))
        dl = quat.rotate(quat.conj(Wb), d)
        bad = (dl[:, 1] < 0) & (sign * dl[:, 0] < sin_m)
        stats["arm_frames_clamped"][side] = int(bad.sum())
        if not bad.any():
            continue
        new = dl.copy()
        new[:, 0] = np.where(bad, sign * sin_m, dl[:, 0])
        rest_len = np.maximum(1.0 - new[:, 0] ** 2 - new[:, 2] ** 2, 0.0)
        new[:, 1] = np.where(bad, -np.sqrt(rest_len), dl[:, 1])
        new = new / np.linalg.norm(new, axis=1, keepdims=True)
        delta_local = quat.between(dl, new)
        delta_world = quat.mul(quat.mul(Wb, delta_local), quat.conj(Wb))
        Wa_new = quat.mul(delta_world, Wa)
        Wp = wr[:, p] if p >= 0 else np.tile(quat.IDENTITY, (bm.n, 1))
        bm.rot[rig.names[arm]] = quat.normalize(quat.mul(quat.conj(Wp), Wa_new))

    ikL, ikR = rig.idx("legik_L"), rig.idx("legik_R")
    lower = rig.idx("lower")
    if ikL is not None and ikR is not None and lower is not None and rig.names[ikL] in bm.pos and rig.names[ikR] in bm.pos:
        rest_gap = abs(rig.rest[ikL][0] - rig.rest[ikR][0])
        PL, _, PpL, WpL, relL = _ik_world(bm, rig, ikL)
        PR, _, PpR, WpR, relR = _ik_world(bm, rig, ikR)
        wp, wr = rig.fk(bm.rot, bm.pos, bm.n, only={lower})
        Wl = wr[:, lower]
        side_axis = quat.rotate(quat.yaw_only(Wl), np.broadcast_to(np.array([1.0, 0, 0]), (bm.n, 3)))
        gap = np.sum((PL - PR) * side_axis, axis=1)
        want = min_feet_gap * rest_gap
        short = gap < want
        tol = planted_tol * rig.leg_length()
        wL = _airborne_weight(PL[:, 1] - rig.rest[ikL][1] >= tol, ramp)
        wR = _airborne_weight(PR[:, 1] - rig.rest[ikR][1] >= tol, ramp)
        moved = short & ((wL > 0) | (wR > 0))
        stats["feet_frames_clamped"] = int(moved.sum())
        stats["feet_frames_crossed_on_floor"] = int((short & ~moved).sum())
        if moved.any():
            need = np.where(short, want - gap, 0.0)
            # both feet in the air: half each (as before); one in the air: it takes the whole push
            PL = PL + (need * wL * (1 - 0.5 * wR))[:, None] * side_axis
            PR = PR - (need * wR * (1 - 0.5 * wL))[:, None] * side_axis
            bm.pos[rig.names[ikL]] = quat.rotate(quat.conj(WpL), PL - PpL) - relL
            bm.pos[rig.names[ikR]] = quat.rotate(quat.conj(WpR), PR - PpR) - relR
    return stats


def _airborne_weight(up: np.ndarray, ramp: int) -> np.ndarray:
    """1 in the air, 0 on the floor, ramping over `ramp` frames next to a floor frame."""
    if up.all():
        return np.ones(len(up))
    if not up.any():
        return np.zeros(len(up))
    return np.clip(distance_transform_edt(up) / max(ramp, 1), 0.0, 1.0)


def apply_motion_fixups(bm: BoneMotion, rig: Rig, fixups: dict | None = None) -> dict:
    f = dict(DEFAULT_FIXUPS)
    f.update(fixups or {})
    report = {}
    if f.get("clamp_limbs"):
        report["clamp_limbs"] = clamp_limbs(bm, rig)
    if f.get("foot_grounding"):
        report["foot_grounding"] = ground_feet(bm, rig)
    return report
