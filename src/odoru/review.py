"""Render-free review of a take: framing, foot contact, cuts, mouth and beat metrics from the VMDs alone.

Everything here is forward kinematics + a pinhole projection, so a 12.5 s take is checked in about a second
instead of a Blender render. Conventions (checked against Blender renders, see
docs/features/framing-fancam-review.md):

* Camera: the VMD camera as MMD Tools imports it (camera.camera_basis). Keys one frame apart are cuts
  (constant interpolation, as MMD Tools sets them); other segments follow the VMD per-channel Bezier curves.
* Body points come from FK of the dance on the model's own rest skeleton. Feet use the 足ＩＫ/つま先ＩＫ
  bones (the targets MMD's IK solver reaches), so feet are where the renderer puts them; knees and other
  IK-driven joints use the stored FK rotations and are approximate.

Metrics with a published definition follow it and say so in the output: DanceCamera3D's per-bone visibility
and Dancer Missing Rate (my_utils/detect_bone_mask.py, scripts/evaluate.py), EDGE's PFC (eval/eval_pfc.py)
and Bailando's beat-align score (utils/beat_align_score.py).
"""

from __future__ import annotations

import math
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter
from scipy.signal import argrelextrema

from . import quat, smpl
from .camera import FULL_BODY, SHOT_MARGIN, SHOTS, camera_basis, in_frame, project, promised
from .dance.procedural import BeatClock
from .lipsync import MORPH_CANDIDATES, VOWELS
from .motion import BoneMotion
from .pmx import PmxModel
from .rig import Rig
from .vmd import Motion

FPS = 30.0
MMD_UNIT_M = 0.08  # 1 MMD unit ~ 8 cm

# DanceCamera3D's 60 "simplify_bones" (my_utils/mmd_skeleton.py); the ones a model has are scored
DC3D_BONES = ["下半身", "上半身", "上半身2", "首", "頭", "両目", "左目", "右目", "左足", "左ひざ", "左足首", "左つま先",
              "右足", "右ひざ", "右足首", "右つま先", "左肩P", "左肩", "左腕", "左ひじ", "左手首", "左腕捩", "左手捩",
              "左親指０", "左親指１", "左親指２", "左人指１", "左人指２", "左人指３", "左中指１", "左中指２", "左中指３",
              "左薬指１", "左薬指２", "左薬指３", "左小指１", "左小指２", "左小指３", "右肩P", "右肩", "右腕", "右ひじ",
              "右手首", "右腕捩", "右手捩", "右親指０", "右親指１", "右親指２", "右人指１", "右人指２", "右人指３",
              "右中指１", "右中指２", "右中指３", "右薬指１", "右薬指２", "右薬指３", "右小指１", "右小指２", "右小指３"]
# joints where a frame edge makes an awkward crop (cinematography rule of thumb: do not cut at joints)
CROP_JOINTS = ("knee_L", "knee_R", "ankle_L", "ankle_R", "elbow_L", "elbow_R", "wrist_L", "wrist_R", "hips", "neck")
PASS_PCT = {"full_body": 95.0, "medium": 90.0, "close": 95.0, "fancam": 98.0}
CUT_TOL_MS = 50.0  # 1.5 frames at 30 fps, the same 50 ms as the BAS sigma


# ----------------------------------------------------------------------------- camera sampling
@dataclass
class CameraPath:
    """Per-frame VMD camera parameters (MMD units/radians/degrees) and the frames where cuts land."""

    target: np.ndarray  # (n,3)
    distance: np.ndarray  # (n,) VMD value, negative = in front of the target
    rot: np.ndarray  # (n,3) VMD rotation (x stored negated: positive = camera below looking up)
    fov: np.ndarray  # (n,) vertical field of view, degrees
    cuts: list[int]  # frame f where the picture jumps between f-1 and f
    keys: list[int]  # keyed frames

    @property
    def n(self) -> int:
        return len(self.fov)


def _bezier_y_at_x(u: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> np.ndarray:
    """VMD interpolation curve: cubic Bezier (0,0),(x1,y1),(x2,y2),(1,1) on 0..1, evaluated at x = u."""
    if x1 == y1 and x2 == y2:
        return u
    lo, hi = np.zeros_like(u), np.ones_like(u)
    for _ in range(30):
        t = 0.5 * (lo + hi)
        it = 1 - t
        x = 3 * it * it * t * x1 + 3 * it * t * t * x2 + t ** 3
        lo = np.where(x < u, t, lo)
        hi = np.where(x < u, hi, t)
    t = 0.5 * (lo + hi)
    it = 1 - t
    return 3 * it * it * t * y1 + 3 * it * t * t * y2 + t ** 3


def sample_camera(motion: Motion, n: int) -> CameraPath:
    keys = sorted(motion.cameras, key=lambda k: k.frame)
    if not keys:
        raise ValueError("camera VMD has no camera keys")
    keys = list({k.frame: k for k in keys}.values())
    frames = np.array([k.frame for k in keys])
    vals = np.array([[*k.position, k.distance, *k.rotation, float(k.fov)] for k in keys], dtype=np.float64)
    chan_off = [0, 4, 8, 16, 12, 12, 12, 20]  # byte offset of each channel's (x1, x2, y1, y2): x y z dist rx ry rz fov
    out = np.empty((n, 8))
    t = np.arange(n)
    out[:] = vals[np.clip(np.searchsorted(frames, t, side="right") - 1, 0, len(keys) - 1)]
    cuts = []
    for i in range(len(keys) - 1):
        f0, f1 = int(frames[i]), int(frames[i + 1])
        if f1 - f0 <= 1:
            if 0 < f1 < n:
                cuts.append(f1)
            continue
        sel = (t > f0) & (t < f1)
        if not sel.any():
            continue
        u = (t[sel] - f0) / (f1 - f0)
        ib = keys[i + 1].interp
        for c in range(8):
            o = chan_off[c]
            x1, x2, y1, y2 = ((ib[o] / 127, ib[o + 1] / 127, ib[o + 2] / 127, ib[o + 3] / 127) if len(ib) >= 24
                              else (20 / 127, 107 / 127, 20 / 127, 107 / 127))
            out[sel, c] = vals[i, c] + (vals[i + 1, c] - vals[i, c]) * _bezier_y_at_x(u, x1, y1, x2, y2)
    return CameraPath(target=out[:, :3], distance=out[:, 3], rot=out[:, 4:7], fov=out[:, 7], cuts=cuts,
                      keys=[int(f) for f in frames])


# ----------------------------------------------------------------------------- body points from FK
def head_top_offset(model: PmxModel, rig: Rig) -> np.ndarray:
    """Rest-pose offset from 頭 up to the top of the mesh."""
    head = rig.idx("head")
    if head is None or not len(model.positions):
        return np.array([0.0, 1.5, 0.0])
    return np.array([0.0, max(float(model.positions[:, 1].max()) - rig.rest[head][1], 0.0), 0.0])


def hand_tip_offset(rig: Rig, side: str) -> np.ndarray:
    """Rest-pose offset from 手首 to roughly the fingertips."""
    w, e, m1 = rig.idx(f"wrist_{side}"), rig.idx(f"elbow_{side}"), rig.idx(f"middle1_{side}")
    if w is None:
        return np.zeros(3)
    if m1 is not None:
        return (rig.rest[m1] - rig.rest[w]) * 1.9
    tail = rig.tails[w] - rig.rest[w]
    if np.linalg.norm(tail) > 1e-3:
        return tail
    return (rig.rest[w] - rig.rest[e]) * 0.4 if e is not None else np.zeros(3)


STICK = [("head_top", "head"), ("head", "neck"), ("neck", "upper"), ("upper", "lower"),
         ("neck", "shoulder_L"), ("shoulder_L", "elbow_L"), ("elbow_L", "wrist_L"), ("wrist_L", "hand_L"),
         ("neck", "shoulder_R"), ("shoulder_R", "elbow_R"), ("elbow_R", "wrist_R"), ("wrist_R", "hand_R"),
         ("lower", "hip_L"), ("hip_L", "knee_L"), ("knee_L", "ankle_L"), ("ankle_L", "toe_L"),
         ("lower", "hip_R"), ("hip_R", "knee_R"), ("knee_R", "ankle_R"), ("ankle_R", "toe_R")]


def body_points(model: PmxModel, rig: Rig, bm: BoneMotion) -> dict[str, np.ndarray]:
    """Per-frame world positions (n,3): head_top, head, neck, upper, lower, hips (mid hip joint), shoulder_L/R (腕),
    elbow, wrist, hand (fingertip estimate), hip_L/R (足), knee, ankle (足ＩＫ if present), toe (つま先ＩＫ if present)."""
    roles = ["head", "neck", "upper", "upper2", "lower", "center"]
    for s in "LR":
        roles += [f"{r}_{s}" for r in ("arm", "elbow", "wrist", "leg", "knee", "ankle", "toe", "legik", "toeik")]
    idx = {r: rig.idx(r) for r in roles if rig.idx(r) is not None}
    wp, wr = rig.fk(bm.rot, bm.pos, bm.n, only=set(idx.values()))
    out: dict[str, np.ndarray] = {}
    h = idx.get("head")
    if h is not None:
        out["head"] = wp[:, h]
        out["head_top"] = wp[:, h] + quat.rotate(wr[:, h], np.broadcast_to(head_top_offset(model, rig), (bm.n, 3)))
    for name in ("neck", "upper", "lower"):
        if name in idx:
            out[name] = wp[:, idx[name]]
    if "lower" not in out and "center" in idx:
        out["lower"] = wp[:, idx["center"]]
    for s in "LR":
        for src, dst in (("arm", "shoulder"), ("elbow", "elbow"), ("wrist", "wrist"), ("leg", "hip"), ("knee", "knee")):
            if f"{src}_{s}" in idx:
                out[f"{dst}_{s}"] = wp[:, idx[f"{src}_{s}"]]
        w = idx.get(f"wrist_{s}")
        if w is not None:
            out[f"hand_{s}"] = wp[:, w] + quat.rotate(wr[:, w], np.broadcast_to(hand_tip_offset(rig, s), (bm.n, 3)))
        a = idx.get(f"legik_{s}", idx.get(f"ankle_{s}"))
        if a is not None:
            out[f"ankle_{s}"] = wp[:, a]
        t = idx.get(f"toeik_{s}", idx.get(f"toe_{s}"))
        if t is not None or a is not None:
            out[f"toe_{s}"] = wp[:, t if t is not None else a]
    if "hip_L" in out and "hip_R" in out:
        out["hips"] = 0.5 * (out["hip_L"] + out["hip_R"])
    elif "lower" in out:
        out["hips"] = out["lower"]
    return out


def _dc3d_positions(rig: Rig, bm: BoneMotion, pts: dict) -> tuple[list[str], np.ndarray]:
    """World positions of DanceCamera3D's simplified bones present on the model (feet from the IK targets)."""
    index = {nm: i for i, nm in reversed(list(enumerate(rig.names)))}
    names = [b for b in DC3D_BONES if b in index]
    wp, _ = rig.fk(bm.rot, bm.pos, bm.n, only={index[b] for b in names})
    P = []
    for b in names:
        side = "L" if b.startswith("左") else "R"
        if b.endswith("足首") and f"ankle_{side}" in pts:
            P.append(pts[f"ankle_{side}"])
        elif b.endswith("つま先") and f"toe_{side}" in pts:
            P.append(pts[f"toe_{side}"])
        else:
            P.append(wp[:, index[b]])
    return names, (np.stack(P, 1) if P else np.zeros((bm.n, 0, 3)))


def dc3d_bone_mask(P: np.ndarray, eye, right, up, fwd, fov_deg) -> np.ndarray:
    """DanceCamera3D's bone mask, verbatim: a bone is visible when its angle from the view axis is within fov/2 in
    both the camera's y-z and x-z planes. Their check uses the vertical FOV on both axes (aspect is ignored)."""
    k2e = P - eye[:, None]
    yz = k2e - right[:, None] * np.sum(k2e * right[:, None], -1, keepdims=True)
    xz = k2e - up[:, None] * np.sum(k2e * up[:, None], -1, keepdims=True)
    cos_fov = np.cos(np.radians(fov_deg) * 0.5)[:, None]
    a = np.sum(yz * fwd[:, None], -1) >= cos_fov * np.linalg.norm(yz, axis=-1)
    b = np.sum(xz * fwd[:, None], -1) >= cos_fov * np.linalg.norm(xz, axis=-1)
    return a & b


# ----------------------------------------------------------------------------- framing
def shot_spans(cuts: list[int], n: int) -> list[tuple[int, int]]:
    b = [0] + sorted(c for c in cuts if 0 < c < n) + [n]
    return [(x, y) for x, y in zip(b[:-1], b[1:]) if y > x]


def size_class(body_h_in_frames: float) -> str:
    """Shot size from how many body heights the frame is tall at the dancer (the standard shot-size scale)."""
    if body_h_in_frames >= 0.9:
        return "full_body"
    return "medium" if body_h_in_frames >= 0.6 else "close"


def _promise_class(kind: str) -> str:
    if kind in ("wide", "full", "low_hero", "high", "full_body"):
        return "full_body"
    return kind if kind in ("medium", "close", "fancam") else "full_body"


def framing(cp: CameraPath, pts: dict, aspect: float, height: float, shots: list[dict] | None = None,
            dc3d: tuple[list[str], np.ndarray] | None = None, fps: float = FPS) -> list[dict]:
    """Per-shot framing report. Shot kinds come from `shots` (make_camera_vmd's list) when given, else from size."""
    n = cp.n
    eye, right, up, fwd = camera_basis(cp.target, cp.distance, cp.rot)
    names = [k for k in pts]
    P = np.stack([pts[k] for k in names], 1)
    ndc = project(P, eye, right, up, fwd, cp.fov, aspect)
    col = {k: i for i, k in enumerate(names)}
    vis = in_frame(ndc)
    toes = [k for k in ("toe_L", "toe_R") if k in pts]
    floor = min(0.0, min(float(pts[k][:, 1].min()) for k in toes)) if toes else 0.0
    eye_h = eye[:, 1] - floor
    for k in toes:  # a camera under the stage floor cannot see the feet even when they are inside the frustum
        vis[:, col[k]] &= eye_h > 0
    depth_body = np.einsum("nc,nc->n", pts["hips"] - eye, fwd) if "hips" in pts else -cp.distance
    frame_h = 2 * np.maximum(depth_body, 1e-6) * np.tan(np.radians(cp.fov) / 2) / max(height, 1e-6)
    dm = dc3d_bone_mask(dc3d[1], eye, right, up, fwd, cp.fov) if dc3d and dc3d[1].shape[1] else None
    out = []
    for si, (a, b) in enumerate(shot_spans(cp.cuts, n)):
        mid_t = (a + b) / 2 / fps
        declared = None
        if shots:
            hit = [s for s in shots if float(s.get("start_s", s.get("start", 0))) - 1e-3 <= mid_t
                   <= float(s.get("end_s", s.get("end", 1e9))) + 1e-3]
            declared = hit[0].get("shot") if hit else None
        size = size_class(float(np.median(frame_h[a:b])))
        kind = declared or size
        cls = _promise_class(kind)
        pn, PP, MM = promised(pts, "fancam" if cls == "fancam" else ("wide" if cls == "full_body" else cls))
        rep: dict = {"shot": si, "start_s": round(a / fps, 3), "end_s": round(b / fps, 3), "frames": b - a,
                     "kind": kind, "kind_source": "declared" if declared else "frame size",
                     "frame_height_in_body_heights": round(float(np.median(frame_h[a:b])), 2),
                     "size_class": size, "camera_min_height": round(float(eye_h[a:b].min()), 2),
                     "camera_under_floor_pct": round(100.0 * float((eye_h[a:b] <= 0).mean()), 1)}
        promise = {}
        all_in = np.ones(b - a, bool)
        for j, k in enumerate(pn):
            act = MM[a:b, j]
            v = vis[a:b, col[k]]
            if act.any():
                promise[k] = round(100.0 * float(v[act].mean()), 1)
            all_in &= v | ~act
        rep["promised_in_frame_pct"] = promise
        rep["all_promised_in_frame_pct"] = round(100.0 * float(all_in.mean()), 1)
        thr = PASS_PCT[cls]
        rep["promise"] = {"points": pn, "threshold_pct": thr, "pass": bool(100.0 * all_in.mean() >= thr)}
        if cls == "medium":
            raised = MM[a:b, [j for j, k in enumerate(pn) if k.startswith("hand_")]]
            rep["promise"]["raised_hand_frames"] = int(raised.any(1).sum()) if raised.size else 0
        crops = {}
        for k in CROP_JOINTS:
            if k in col:
                x = ndc[a:b, col[k]]
                on_edge = ((np.abs(np.abs(x[:, 0]) - 1) <= 0.08) & (np.abs(x[:, 1]) <= 1.08)) | \
                          ((np.abs(np.abs(x[:, 1]) - 1) <= 0.08) & (np.abs(x[:, 0]) <= 1.08))
                pct = 100.0 * float((on_edge & (x[:, 2] > 0)).mean())
                if pct > 0:
                    crops[k] = round(pct, 1)
        rep["edge_crop_pct"] = crops
        worst = None
        if not all_in.all():
            worst = a + int(np.argmin(all_in))
        rep["worst_frame"] = worst if worst is not None else (a + b) // 2
        if dm is not None:
            rep["dc3d_dancer_missing_pct"] = round(100.0 * float((dm[a:b].sum(1) == 0).mean()), 1)
            rep["dc3d_bone_visibility_pct"] = round(100.0 * float(dm[a:b].mean()), 1)
        out.append(rep)
    return out


# ----------------------------------------------------------------------------- cuts vs downbeats
def grid_downbeats(bpm: float, offset_s: float, start: float, dur: float) -> np.ndarray:
    """Downbeats of an exact 4/4 grid whose bar 1 starts at offset_s (song time), in take time."""
    bar = 4 * 60.0 / bpm
    k0 = math.floor((start - offset_s) / bar) - 1
    t = offset_s + bar * np.arange(k0, k0 + int(dur / bar) + 4) - start
    return t[(t >= -bar) & (t <= dur + bar)]


def grid_beats(bpm: float, offset_s: float, start: float, dur: float) -> np.ndarray:
    p = 60.0 / bpm
    k0 = math.floor((start - offset_s) / p) - 1
    t = offset_s + p * np.arange(k0, k0 + int(dur / p) + 4) - start
    return t[(t >= 0) & (t <= dur)]


def cut_errors(cuts: list[int], downbeats: np.ndarray, beats: np.ndarray | None = None, fps: float = FPS) -> dict:
    """Signed error (ms, + = cut after the beat) from each cut to the nearest downbeat and, if given, the nearest beat.
    A cut is at frame f, i.e. f/fps seconds into the take; 1 frame = 33 ms at 30 fps."""
    out: dict = {"cuts": len(cuts)}
    t = np.array(cuts, float) / fps
    for name, ref in (("downbeat", downbeats), ("beat", beats)):
        if ref is None:
            continue
        d = np.asarray(ref, float)
        if not len(cuts) or not len(d):
            out[f"to_{name}_ms"] = []
            out[f"to_{name}_max_abs_ms"] = None
            continue
        e = (t - d[np.argmin(np.abs(t[:, None] - d[None]), 1)]) * 1000.0
        out[f"to_{name}_ms"] = [round(float(x), 1) for x in e]
        out[f"to_{name}_median_abs_ms"] = round(float(np.median(np.abs(e))), 1)
        out[f"to_{name}_max_abs_ms"] = round(float(np.abs(e).max()), 1)
    return out


def cut_issues(tracked: dict) -> list[dict]:
    """The cut rule: every cut lands within CUT_TOL_MS of a tracked beat. Cuts are planned on downbeats, but the
    pull-out half a bar after a drop is on beat 3 by design, so the distance to the nearest beat is what is judged."""
    off = tracked.get("to_beat_max_abs_ms")
    if off is None or off <= CUT_TOL_MS:
        return []
    return [{"area": "camera", "where": "cuts",
             "what": f"a cut lands {off} ms from the nearest tracked beat (cut-to-beat errors {tracked['to_beat_ms']} ms)",
             "fix": "snap shot starts to downbeats (analysis.json) or pass explicit shot times"}]


# ----------------------------------------------------------------------------- feet
def foot_report(pts: dict, rig: Rig, fps: float = FPS) -> dict:
    """Planted-foot skate and floor penetration from the 足ＩＫ/つま先ＩＫ world positions.

    A foot counts as planted while 足ＩＫ is within 5 % of the leg length of its rest height (the same height
    tolerance as the foot_grounding fix-up, no speed condition). Skate = horizontal speed while planted."""
    L = rig.leg_length()
    rep: dict = {"units": "MMD units (1 unit ~ 8 cm)", "planted_height_tol": round(0.05 * L, 3)}
    for s in "LR":
        ik, tik = rig.idx(f"legik_{s}"), rig.idx(f"toeik_{s}")
        if f"ankle_{s}" not in pts:
            continue
        A = pts[f"ankle_{s}"]
        floor_a = rig.rest[ik][1] if ik is not None else float(A[:, 1].min())
        h = A[:, 1] - floor_a
        planted = h < 0.05 * L
        v = np.zeros(len(A))
        v[1:] = np.linalg.norm(np.diff(A[:, [0, 2]], axis=0), axis=1)
        both = planted & np.r_[False, planted[:-1]]
        toe = pts.get(f"toe_{s}")
        floor_t = rig.rest[tik][1] if tik is not None else 0.0
        pen = max(0.0, float(-(h.min()))) if len(h) else 0.0
        pen_t = max(0.0, float(floor_t - toe[:, 1].min())) if toe is not None else 0.0
        rep[s] = {"planted_pct": round(100.0 * float(planted.mean()), 1),
                  "skate_mean_per_frame": round(float(v[both].mean()), 4) if both.any() else 0.0,
                  "skate_p95_per_frame": round(float(np.percentile(v[both], 95)), 4) if both.any() else 0.0,
                  "penetration_max": round(max(pen, pen_t), 4),
                  "penetration_max_cm": round(max(pen, pen_t) * MMD_UNIT_M * 100, 2)}
    sides = [rep[s] for s in "LR" if s in rep]
    if sides:
        rep["skate_mean_per_frame"] = round(float(np.mean([x["skate_mean_per_frame"] for x in sides])), 4)
        rep["penetration_max"] = round(max(x["penetration_max"] for x in sides), 4)
    return rep


def pfc_edge(joints: np.ndarray, up_dir: int = 1, dt: float = 1 / 30) -> float:
    """EDGE's Physical Foot Contact score (Stanford-TML/EDGE eval/eval_pfc.py) for one clip, x10^4.

    joints: (S,24,3) SMPL-layout joint positions in metres at 30 fps. EDGE's motions are z-up (up_dir=2); odoru's
    SMPL space is y-up (up_dir=1). Otherwise verbatim: root acceleration (up component clamped at >= 0)
    normalised by its max over the clip, times the slower of ankle/foot horizontal speed (m/frame) per side."""
    flat = [i for i in range(3) if i != up_dir]
    root_v = (joints[1:, 0, :] - joints[:-1, 0, :]) / dt
    root_a = (root_v[1:] - root_v[:-1]) / dt
    root_a[:, up_dir] = np.maximum(root_a[:, up_dir], 0)
    root_a = np.linalg.norm(root_a, axis=-1)
    root_a = root_a / max(float(root_a.max()), 1e-12)
    feet = joints[:, [7, 10, 8, 11]]
    foot_v = np.linalg.norm(feet[2:, :, flat] - feet[1:-1, :, flat], axis=-1)
    mins = np.stack([np.minimum(foot_v[:, 0], foot_v[:, 1]), np.minimum(foot_v[:, 2], foot_v[:, 3])], 1)
    return float((mins[:, 0] * mins[:, 1] * root_a).mean() * 10000)


def smpl_joints(local: np.ndarray, trans: np.ndarray) -> np.ndarray:
    wp, _ = smpl.fk(local, trans)
    return wp


def mmd_as_smpl_joints(pts: dict) -> np.ndarray | None:
    """Pelvis/ankle/foot stand-ins from MMD FK (下半身, 足ＩＫ, つま先ＩＫ) in metres, SMPL joint slots 0/7/8/10/11."""
    need = ("lower", "ankle_L", "ankle_R", "toe_L", "toe_R")
    if not all(k in pts for k in need):
        return None
    n = len(pts["lower"])
    J = np.zeros((n, 24, 3))
    for slot, k in ((0, "lower"), (7, "ankle_L"), (8, "ankle_R"), (10, "toe_L"), (11, "toe_R")):
        J[:, slot] = pts[k] * MMD_UNIT_M
    return J


# ----------------------------------------------------------------------------- mouth
VOWEL_MORPHS = {c for v in VOWELS for c in MORPH_CANDIDATES[v]}  # あ/ア/a/A ... as make_lipsync writes them


def mouth_open(lip: Motion, n: int, threshold: float = 0.12) -> np.ndarray:
    act = np.zeros(n)
    keys: dict[str, list] = {}
    for k in lip.morphs:
        if k.name in VOWEL_MORPHS:
            keys.setdefault(k.name, []).append(k)
    for ks in keys.values():
        ks.sort(key=lambda k: k.frame)
        act = np.maximum(act, np.interp(np.arange(n), [k.frame for k in ks], [k.weight for k in ks]))
    return act > threshold


def mouth_report(mouth: np.ndarray, vocal: np.ndarray, guard_frames: int = 1) -> dict:
    """Mouth open while singing vs. during instrumental frames. Instrumental frames within guard_frames of a vocal
    frame are not scored: one-frame gaps between sung notes are shorter than a mouth can close (33 ms at 30 fps)."""
    near = binary_dilation(vocal, iterations=guard_frames) if guard_frames > 0 and vocal.any() else vocal
    inst = ~near
    return {"vocal_frames": int(vocal.sum()), "instrumental_frames": int(inst.sum()),
            "instrumental_guard_frames": guard_frames,
            "mouth_open_while_singing_pct": round(100.0 * float(mouth[vocal].mean()), 1) if vocal.any() else None,
            "mouth_open_in_instrumental_pct": round(100.0 * float(mouth[inst].mean()), 1) if inst.any() else None}


def vocal_activity(vocals_path: str | Path, n: int, start: float, duration: float | None, fps: float = FPS) -> np.ndarray:
    """Frames where the vocal stem is above -20 dB of its own loud (95th percentile) level."""
    from .audio import load_audio

    sr = 16000
    y = load_audio(vocals_path, sr=sr, start=start, duration=duration)
    hop = int(sr / fps)
    m = min(n, len(y) // hop)
    rms = np.sqrt(np.mean(y[: m * hop].reshape(m, hop) ** 2, axis=1)) if m else np.zeros(0)
    act = np.zeros(n, bool)
    if m:
        act[:m] = rms > 0.1 * max(float(np.percentile(rms, 95)), 1e-9)
    return act


# ----------------------------------------------------------------------------- beats
def kinematic_beats(joints: np.ndarray, fps: float = FPS) -> tuple[np.ndarray, np.ndarray]:
    """Bailando's motion beats (utils/beat_align_score.py calc_db): local minima of the mean joint speed after a
    Gaussian blur of sigma 5 frames at 60 fps (scaled to this fps). Returns (beat frame indices, speed)."""
    vel = np.mean(np.sqrt(np.sum((joints[1:] - joints[:-1]) ** 2, axis=2)), axis=1)
    vel = gaussian_filter(vel, 5 * fps / 60.0)
    return argrelextrema(vel, np.less)[0], vel


def bas(music_beats_f: np.ndarray, motion_beats_f: np.ndarray, sigma_frames: float = 1.5) -> float:
    """Bailando's beat-align score (BA): mean over music beats of exp(-min_d^2 / (2 sigma^2)), sigma^2 = 9 at
    60 fps = 1.5 frames at 30 fps (50 ms)."""
    mb = np.asarray(music_beats_f, float)
    kb = np.asarray(motion_beats_f, float)
    if not len(mb) or not len(kb):
        return 0.0
    d2 = np.min((kb[None, :] - mb[:, None]) ** 2, axis=1)
    return float(np.mean(np.exp(-d2 / 2 / sigma_frames ** 2)))


def phase_stats(kin_t: np.ndarray, beats_t: np.ndarray, bins: int = 8) -> dict:
    """Phase of each kinematic beat inside the music beat it falls in (0 = on the beat), as an 8-bin histogram
    centred on the beat, first-harmonic vector strength R and mean phase, and the share within +-50 ms."""
    beats_t = np.asarray(beats_t, float)
    kin_t = np.asarray(kin_t, float)
    if len(beats_t) < 2 or not len(kin_t):
        return {"histogram": [0] * bins, "R": 0.0, "mean_phase_beats": None, "within_50ms_pct": 0.0, "chance_pct": 0.0}
    clock = BeatClock(list(beats_t), 120.0)
    ph = np.mod(clock.beat_at(kin_t), 1.0)
    hist = np.bincount(np.floor(np.mod(ph + 0.5 / bins, 1.0) * bins).astype(int) % bins, minlength=bins)
    z = np.mean(np.exp(2j * np.pi * ph))
    near = np.min(np.abs(kin_t[:, None] - beats_t[None]), axis=1)
    period = float(np.median(np.diff(beats_t)))
    return {"histogram": [int(x) for x in hist], "R": round(float(abs(z)), 3),
            "mean_phase_beats": round(float(np.angle(z) / (2 * np.pi)), 3),
            "within_50ms_pct": round(100.0 * float((near <= 0.05).mean()), 1),
            "chance_pct": round(100.0 * min(1.0, 0.1 / period), 1)}


def beat_report(joints: np.ndarray, beat_sources: dict[str, np.ndarray], fps: float = FPS, seed: int = 0,
                random_draws: int = 200) -> dict:
    """BAS of the motion and its controls (half-beat shifted, random beats) against each beat source."""
    kb, _ = kinematic_beats(joints, fps)
    n = len(joints)
    rng = np.random.default_rng(seed)
    out: dict = {"kinematic_beats": int(len(kb)), "fps": fps, "sigma_frames": 1.5 * fps / 30.0,
                 "definition": "Bailando BA (utils/beat_align_score.py), sigma 50 ms, motion beats = minima of "
                               "mean joint speed after a 5-frame@60fps Gaussian"}
    for name, bt in beat_sources.items():
        bt = np.asarray(bt, float)
        bt = bt[(bt >= 0) & (bt <= (n - 1) / fps)]
        mbf = np.round(bt * fps)
        period_f = float(np.median(np.diff(bt))) * fps if len(bt) > 1 else 15.0
        rnd = [bas(mbf, np.sort(rng.uniform(0, n - 1, len(kb)))) for _ in range(random_draws)]
        out[name] = {"music_beats": int(len(bt)),
                     "kinematic_per_music_beat": round(len(kb) / max(len(bt), 1), 2),
                     "bas": round(bas(mbf, kb), 3),
                     "bas_half_beat_shifted": round(bas(mbf, kb + period_f / 2), 3),
                     "bas_random_beats": round(float(np.mean(rnd)), 3),
                     "phase": phase_stats(kb / fps, bt)}
    return out


# ----------------------------------------------------------------------------- storyboard raster
_FONT = {  # 5x7 glyphs, one int per row, bit 4 = leftmost pixel
    "A": (14, 17, 17, 31, 17, 17, 17), "B": (30, 17, 17, 30, 17, 17, 30), "C": (14, 17, 16, 16, 16, 17, 14),
    "D": (30, 17, 17, 17, 17, 17, 30), "E": (31, 16, 16, 30, 16, 16, 31), "F": (31, 16, 16, 30, 16, 16, 16),
    "G": (14, 17, 16, 23, 17, 17, 15), "H": (17, 17, 17, 31, 17, 17, 17), "I": (14, 4, 4, 4, 4, 4, 14),
    "J": (7, 2, 2, 2, 2, 18, 12), "K": (17, 18, 20, 24, 20, 18, 17), "L": (16, 16, 16, 16, 16, 16, 31),
    "M": (17, 27, 21, 21, 17, 17, 17), "N": (17, 17, 25, 21, 19, 17, 17), "O": (14, 17, 17, 17, 17, 17, 14),
    "P": (30, 17, 17, 30, 16, 16, 16), "Q": (14, 17, 17, 17, 21, 18, 13), "R": (30, 17, 17, 30, 20, 18, 17),
    "S": (15, 16, 16, 14, 1, 1, 30), "T": (31, 4, 4, 4, 4, 4, 4), "U": (17, 17, 17, 17, 17, 17, 14),
    "V": (17, 17, 17, 17, 17, 10, 4), "W": (17, 17, 17, 21, 21, 21, 10), "X": (17, 17, 10, 4, 10, 17, 17),
    "Y": (17, 17, 10, 4, 4, 4, 4), "Z": (31, 1, 2, 4, 8, 16, 31), "0": (14, 17, 19, 21, 25, 17, 14),
    "1": (4, 12, 4, 4, 4, 4, 14), "2": (14, 17, 1, 2, 4, 8, 31), "3": (31, 2, 4, 2, 1, 17, 14),
    "4": (2, 6, 10, 18, 31, 2, 2), "5": (31, 16, 30, 1, 1, 17, 14), "6": (6, 8, 16, 30, 17, 17, 14),
    "7": (31, 1, 2, 4, 8, 8, 8), "8": (14, 17, 17, 14, 17, 17, 14), "9": (14, 17, 17, 15, 1, 2, 12),
    ".": (0, 0, 0, 0, 0, 12, 12), "-": (0, 0, 0, 31, 0, 0, 0), "%": (24, 25, 2, 4, 8, 19, 3),
    ":": (0, 12, 12, 0, 12, 12, 0), "/": (0, 1, 2, 4, 8, 16, 0), "#": (10, 10, 31, 10, 31, 10, 10),
    "+": (0, 4, 4, 31, 4, 4, 0), "<": (2, 4, 8, 16, 8, 4, 2), ">": (8, 4, 2, 1, 2, 4, 8),
    "=": (0, 0, 31, 0, 31, 0, 0), "_": (0, 0, 0, 0, 0, 0, 31), "(": (2, 4, 8, 8, 8, 4, 2),
    ")": (8, 4, 2, 2, 2, 4, 8), " ": (0,) * 7,
}

PAPER = (239, 233, 220)  # storyboard paper
GATE = (32, 34, 40)  # camera gate interior
INK = (36, 33, 30)
PENCIL = (130, 124, 112)
RED = (214, 60, 38)  # director's red pencil = a broken promise
OK = (46, 124, 84)
BODY = (236, 228, 210)
KIND_COL = {"wide": (88, 120, 168), "full": (70, 140, 150), "full_body": (70, 140, 150), "medium": (176, 140, 60),
            "close": (170, 92, 120), "low_hero": (110, 90, 160), "high": (90, 150, 110), "fancam": (196, 110, 52)}


class _Canvas:
    def __init__(self, w: int, h: int, bg=PAPER):
        self.w, self.h = w, h
        self.a = np.empty((h, w, 3), np.uint8)
        self.a[:] = bg

    def rect(self, x0, y0, x1, y1, col):
        x0, x1 = max(0, int(x0)), min(self.w, int(x1))
        y0, y1 = max(0, int(y0)), min(self.h, int(y1))
        if x1 > x0 and y1 > y0:
            self.a[y0:y1, x0:x1] = col

    def frame(self, x0, y0, x1, y1, col, t=1):
        self.rect(x0, y0, x1, y0 + t, col)
        self.rect(x0, y1 - t, x1, y1, col)
        self.rect(x0, y0, x0 + t, y1, col)
        self.rect(x1 - t, y0, x1, y1, col)

    def disc(self, cx, cy, r, col, clip=None):
        x0, x1 = int(cx - r - 1), int(cx + r + 2)
        y0, y1 = int(cy - r - 1), int(cy + r + 2)
        if clip:
            x0, y0, x1, y1 = max(x0, clip[0]), max(y0, clip[1]), min(x1, clip[2]), min(y1, clip[3])
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, self.w), min(y1, self.h)
        if x1 <= x0 or y1 <= y0:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1]
        m = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
        self.a[y0:y1, x0:x1][m] = col

    def line(self, p, q, col, r=1.2, clip=None):
        steps = int(max(abs(q[0] - p[0]), abs(q[1] - p[1])) * 1.5) + 1
        if steps > 4000:
            return
        for s in np.linspace(0, 1, steps):
            self.disc(p[0] + (q[0] - p[0]) * s, p[1] + (q[1] - p[1]) * s, r, col, clip)

    def text(self, x, y, s, col, scale=2):
        cx = int(x)
        for ch in s.upper():
            g = _FONT.get(ch, _FONT[" "])
            for ry, bits in enumerate(g):
                for rx in range(5):
                    if bits & (16 >> rx):
                        self.rect(cx + rx * scale, y + ry * scale, cx + (rx + 1) * scale, y + (ry + 1) * scale, col)
            cx += 6 * scale


def storyboard(path: Path, cp: CameraPath, pts: dict, shots_rep: list[dict], aspect: float, fps: float,
               beats_t: np.ndarray, downbeats_t: np.ndarray, ref_beats_t: np.ndarray | None,
               planted: dict[str, np.ndarray], mouth: np.ndarray | None, vocal: np.ndarray | None,
               max_panels: int = 24) -> Path:
    """One PNG: a storyboard panel per shot (the dancer's projected skeleton at the shot's worst frame, promised
    points green when in frame, red arrows when not) above a dope-sheet timeline (beats, cuts, feet, mouth)."""
    n = cp.n
    shots_rep = shots_rep[:max_panels]
    ph = 236
    pw = max(60, int(round(ph * aspect)))
    gap = 18
    cols = max(1, min(len(shots_rep), max(4, 1500 // (pw + gap))))
    rows = int(math.ceil(len(shots_rep) / cols))
    W = max(cols * (pw + gap) + gap, 960)
    lane_h, lanes = 22, 5
    tl_top = gap + rows * (ph + 74)
    H = tl_top + 40 + lanes * (lane_h + 8) + 30
    cv = _Canvas(W, H)
    eye, right, up, fwd = camera_basis(cp.target, cp.distance, cp.rot)
    names = list(pts)
    P = np.stack([pts[k] for k in names], 1)
    ndc = project(P, eye, right, up, fwd, cp.fov, aspect)
    col = {k: i for i, k in enumerate(names)}
    for i, rep in enumerate(shots_rep):
        r, c = divmod(i, cols)
        x0, y0 = gap + c * (pw + gap), gap + r * (ph + 74)
        f = int(rep["worst_frame"])
        cv.rect(x0, y0, x0 + pw, y0 + ph, GATE)
        clip = (x0, y0, x0 + pw, y0 + ph)
        m = SHOT_MARGIN.get(rep["kind"], 0.08)
        mx, my = pw * m / 2, ph * m / 2
        for k in range(0, int(pw - 2 * mx), 6):  # dotted safe-area line at the solver margin
            cv.rect(x0 + mx + k, y0 + my, x0 + mx + k + 3, y0 + my + 1, PENCIL)
            cv.rect(x0 + mx + k, y0 + ph - my - 1, x0 + mx + k + 3, y0 + ph - my, PENCIL)
        for k in range(0, int(ph - 2 * my), 6):
            cv.rect(x0 + mx, y0 + my + k, x0 + mx + 1, y0 + my + k + 3, PENCIL)
            cv.rect(x0 + pw - mx - 1, y0 + my + k, x0 + pw - mx, y0 + my + k + 3, PENCIL)

        def px(k):
            x, y, z = ndc[f, col[k]]
            return x0 + (x + 1) / 2 * pw, y0 + (1 - y) / 2 * ph, z

        for a_, b_ in STICK:
            if a_ in col and b_ in col:
                pa, pb = px(a_), px(b_)
                if pa[2] > 0 and pb[2] > 0:
                    cv.line(pa, pb, BODY, 1.6, clip)
        pr = rep["promise"]["points"]
        for k in pr:
            x, y, z = px(k)
            inside = x0 <= x < x0 + pw and y0 <= y < y0 + ph and z > 0
            if inside:
                cv.disc(x, y, 4.5, OK if rep["promise"]["pass"] else (240, 200, 90), clip)
            else:  # red arrow on the frame edge pointing at the lost point
                ex, ey = float(np.clip(x, x0 + 6, x0 + pw - 7)), float(np.clip(y, y0 + 6, y0 + ph - 7))
                dx, dy = x - ex, y - ey
                nrm = math.hypot(dx, dy) or 1.0
                dx, dy = dx / nrm, dy / nrm
                cv.line((ex - dx * 16, ey - dy * 16), (ex, ey), RED, 2.0, clip)
                cv.disc(ex, ey, 4.0, RED, clip)
        cv.frame(x0 - 2, y0 - 2, x0 + pw + 2, y0 + ph + 2, RED if not rep["promise"]["pass"] else INK, 2)
        kind = str(rep["kind"]).replace("_", " ")
        cv.text(x0, y0 + ph + 8, f"#{rep['shot'] + 1} {kind}"[: max(4, pw // 12)], INK)
        cv.text(x0, y0 + ph + 26, f"{rep['start_s']:.1f}-{rep['end_s']:.1f}S", PENCIL)
        pct = rep["all_promised_in_frame_pct"]
        cv.text(x0, y0 + ph + 44, f"IN {pct:.0f}%", OK if rep["promise"]["pass"] else RED)
    # dope-sheet timeline
    tx0, tx1 = 90, W - 20
    def X(t):
        return tx0 + (tx1 - tx0) * t / max(n / fps, 1e-6)
    y = tl_top + 8
    cv.rect(tx0, y + 20, tx1, y + 21, INK)
    for b in beats_t:
        cv.rect(X(b), y + 12, X(b) + 1, y + 20, PENCIL)
    for b in downbeats_t:
        if 0 <= b <= n / fps:
            cv.rect(X(b) - 1, y + 4, X(b) + 1, y + 20, INK)
    if ref_beats_t is not None:
        for b in ref_beats_t:
            cv.rect(X(b), y + 21, X(b) + 1, y + 27, OK)
    cv.text(8, y + 8, "BEAT", INK)
    for c in cp.cuts:  # MMD-style keyframe diamonds at the cuts
        cx = X(c / fps)
        for k in range(6):
            cv.rect(cx - k, y + 6 + k, cx + k + 1, y + 7 + k, RED)
            cv.rect(cx - k, y + 17 - k, cx + k + 1, y + 18 - k, RED)
    y += 40
    cv.text(8, y + 4, "SHOT", INK)
    for rep in shots_rep:
        kc = KIND_COL.get(str(rep["kind"]), PENCIL)
        cv.rect(X(rep["start_s"]) + 1, y, X(rep["end_s"]) - 1, y + lane_h, kc)
        if not rep["promise"]["pass"]:
            for k in range(int(X(rep["start_s"])), int(X(rep["end_s"])), 7):
                cv.rect(k, y + lane_h - 5, k + 4, y + lane_h, RED)
    for label, key in (("FOOT L", "L"), ("FOOT R", "R")):
        y += lane_h + 8
        cv.text(8, y + 4, label, INK)
        cv.rect(tx0, y + lane_h // 2, tx1, y + lane_h // 2 + 1, PENCIL)
        pl = planted.get(key)
        if pl is not None:
            for f0 in np.nonzero(pl)[0]:
                cv.rect(X(f0 / fps), y + 4, X((f0 + 1) / fps) + 1, y + lane_h - 4, INK)
    y += lane_h + 8
    cv.text(8, y + 4, "MOUTH", INK)
    if vocal is not None:
        for f0 in np.nonzero(vocal)[0]:
            cv.rect(X(f0 / fps), y + 2, X((f0 + 1) / fps) + 1, y + 8, PENCIL)
    if mouth is not None:
        sung = binary_dilation(vocal, iterations=1) if vocal is not None and vocal.any() else vocal  # as mouth_report
        for f0 in np.nonzero(mouth)[0]:
            bad = sung is not None and not sung[f0]
            cv.rect(X(f0 / fps), y + 10, X((f0 + 1) / fps) + 1, y + lane_h, RED if bad else INK)
    from .audio import ffmpeg_bin

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([ffmpeg_bin(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                    "-i", "-", "-frames:v", "1", str(path)], input=cv.a.tobytes(), check=True)
    return path


# ----------------------------------------------------------------------------- one call
def review_take(song: str | Path, model: str | Path, dance_vmd: str | Path, camera_vmd: str | Path, out_png: str | Path,
                aspect: float = 9 / 16, lipsync_vmd: str | Path | None = None, vocals: str | Path | None = None,
                shots: list[dict] | None = None, start: float = 0.0, duration: float | None = None,
                grid_bpm: float | None = None, grid_offset_s: float = 0.0, smpl_motion: str | Path | None = None,
                procedural: dict | None = None) -> dict:
    """Review a take without rendering. Returns the JSON report; writes one storyboard PNG to out_png."""
    from . import api

    t0 = time.time()
    a = api.analyze_song(song, start=start, duration=duration)
    n = int(math.ceil(a["duration"] * FPS)) + 1
    m, rig = api.load_model(model)
    H = api.model_height(m)
    from .vmd import read_vmd

    bm = BoneMotion.from_vmd(read_vmd(dance_vmd), n)
    pts = body_points(m, rig, bm)
    cp = sample_camera(read_vmd(camera_vmd), n)
    dc3d = _dc3d_positions(rig, bm, pts)
    shots_rep = framing(cp, pts, aspect, H, shots=shots, dc3d=dc3d)
    dur = a["duration"]
    downbeats = np.asarray(a["downbeats"], float)
    rep: dict = {"duration_s": dur, "frames": n, "aspect": round(aspect, 4), "shots": shots_rep}
    trk_beats = np.asarray(a["beats"], float)
    cuts = {"tolerance_ms": CUT_TOL_MS,
            "rule": "the planner cuts on tracked downbeats, except the pull-out half a bar after a drop (beat 3); "
                    f"a cut more than {CUT_TOL_MS:g} ms from every tracked beat is an issue",
            "tracked": cut_errors(cp.cuts, downbeats, trk_beats)}
    ref_beats = None
    beat_sources = {"tracked_beats": trk_beats}
    if grid_bpm:
        gdb = grid_downbeats(grid_bpm, grid_offset_s, start, dur)
        ref_beats = grid_beats(grid_bpm, grid_offset_s, start, dur)
        cuts["true_grid"] = cut_errors(cp.cuts, gdb, ref_beats)
        cuts["true_grid"]["note"] = ("informational: includes the tracked-beat lag below and up to half a frame "
                                     "(17 ms) of frame rounding")
        beat_sources["grid_beats"] = ref_beats
        trk = np.asarray(a["beats"], float)
        lag = (trk[:, None] - ref_beats[None])
        near = lag[np.arange(len(trk)), np.argmin(np.abs(lag), 1)] if len(ref_beats) else np.zeros(0)
        rep["tracked_beat_lag_ms"] = {"median": round(float(np.median(near)) * 1000, 1) if len(near) else None,
                                      "mean": round(float(np.mean(near)) * 1000, 1) if len(near) else None}
    rep["cuts"] = cuts
    camera_fail = [s for s in shots_rep if not s["promise"]["pass"]]
    rep["feet"] = foot_report(pts, rig)
    sj = mmd_as_smpl_joints(pts)
    pfc: dict = {"definition": "EDGE eval/eval_pfc.py (x10^4, 30 fps, per clip); EDGE paper Table 1 (5 s AIST++ "
                               "clips): EDGE 1.5363, Bailando 1.754, FACT 2.2543, ground truth 1.332"}
    if sj is not None:
        pfc["mmd_fk_adapted"] = round(pfc_edge(sj), 4)
    sm = None
    if smpl_motion:
        sm = smpl.load_smpl_motion(smpl_motion)[:2]
    elif procedural:
        from .dance import procedural as proc

        loc, tr, _ = proc.generate(a, style=procedural.get("style", "cute"), energy=float(procedural.get("energy", 0.6)),
                                   seed=int(procedural.get("seed", 0)), choreography=procedural.get("choreography"))
        sm = (loc, tr)
    if sm is not None:
        pfc["smpl_layout"] = round(pfc_edge(smpl_joints(*sm)), 4)
    rep["pfc"] = pfc
    mouth = vocal = None
    if lipsync_vmd:
        mouth = mouth_open(read_vmd(lipsync_vmd), n)
        mr: dict = {"mouth_open_pct": round(100.0 * float(mouth.mean()), 1)}
        if vocals:
            vocal = vocal_activity(vocals, n, start, duration)
            mr.update(mouth_report(mouth, vocal))
        rep["mouth"] = mr
    jn = [k for k in ("lower", "upper", "neck", "head", "head_top", "shoulder_L", "shoulder_R", "elbow_L", "elbow_R",
                      "wrist_L", "wrist_R", "hand_L", "hand_R", "hip_L", "hip_R", "knee_L", "knee_R", "ankle_L",
                      "ankle_R", "toe_L", "toe_R") if k in pts]
    rep["beats"] = beat_report(np.stack([pts[k] for k in jn], 1), beat_sources)
    issues = []
    for s in shots_rep:
        if s["camera_under_floor_pct"] > 0:
            issues.append({"area": "camera", "where": f"shot {s['shot'] + 1} ({s['kind']}, {s['start_s']}-{s['end_s']} s)",
                           "what": f"camera under the floor in {s['camera_under_floor_pct']}% of frames (lowest "
                                   f"{s['camera_min_height']} units): the floor or stage hides the feet",
                           "fix": "raise the elevation of that shot (less low angle) or regenerate camera.vmd"})
    for s in camera_fail:
        lost = {k: v for k, v in s["promised_in_frame_pct"].items() if v < s["promise"]["threshold_pct"]}
        issues.append({"area": "camera", "where": f"shot {s['shot'] + 1} ({s['kind']}, {s['start_s']}-{s['end_s']} s)",
                       "what": f"promised points in frame {s['all_promised_in_frame_pct']}% < "
                               f"{s['promise']['threshold_pct']}%: {lost}",
                       "fix": "regenerate camera.vmd with make_camera_vmd (framing solver), or pass that shot with "
                              "zoom > 1 / a wider shot type"})
    issues += cut_issues(cuts["tracked"])
    for s in "LR":
        f = rep["feet"].get(s)
        if f and f["penetration_max_cm"] > 1.0:
            issues.append({"area": "feet", "where": f"foot {s}", "what": f"sinks {f['penetration_max_cm']} cm below the floor",
                           "fix": "keep fixups.foot_grounding on"})
    mo = rep.get("mouth", {})
    if mo.get("mouth_open_in_instrumental_pct") and mo["mouth_open_in_instrumental_pct"] > 10:
        issues.append({"area": "mouth", "where": "lip sync", "what": f"mouth open in {mo['mouth_open_in_instrumental_pct']}% of "
                                                   "instrumental frames", "fix": "pass vocals_path (a clean stem) or "
                                                   "vocal_separation='demucs'"})
    rep["issues"] = issues
    rep["verdict"] = {"camera": not any(i["area"] == "camera" for i in issues),
                      "feet": not any(i["area"] == "feet" for i in issues),
                      "mouth": (not any(i["area"] == "mouth" for i in issues)) if "mouth" in rep else None}
    rep["pass"] = not issues
    planted = {}
    L = rig.leg_length()
    for s in "LR":
        ik = rig.idx(f"legik_{s}")
        if f"ankle_{s}" in pts:
            floor = rig.rest[ik][1] if ik is not None else float(pts[f"ankle_{s}"][:, 1].min())
            planted[s] = pts[f"ankle_{s}"][:, 1] - floor < 0.05 * L
    beats_t = np.asarray(a["beats"], float)
    rep["storyboard_png"] = str(storyboard(Path(out_png), cp, pts, shots_rep, aspect, FPS, beats_t, downbeats,
                                           ref_beats, planted, mouth, vocal))
    rep["seconds"] = round(time.time() - t0, 2)
    return rep


__all__ = ["CameraPath", "sample_camera", "body_points", "framing", "cut_errors", "cut_issues", "mouth_report",
           "foot_report", "pfc_edge",
           "kinematic_beats", "bas", "phase_stats", "beat_report", "storyboard", "review_take", "FULL_BODY", "SHOTS"]
