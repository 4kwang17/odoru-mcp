"""Deterministic, beat-synced procedural dance engine (no GPU, no weights).

Moves are authored in SMPL joint space (T-pose rest, +Z forward, +X = body's
left) as functions of the beat phase, so their output goes through exactly
the same retarget path as an ML engine's SMPL output. Legs are solved with an
analytic two-bone IK from planted foot targets, so feet do not slide by
construction; the pelvis is lowered automatically when a foot would be out of
reach.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .. import quat, smpl

STANCE = 0.115  # ankle x offset from the centre line (m)
BASE_DIP = 0.025  # soft knees


def _arr(x, n):
    a = np.asarray(x, dtype=np.float64)
    return np.broadcast_to(a, (n,) + a.shape[1:] if a.ndim and a.shape[0] == n else (n,) + a.shape).copy()


def track(b: np.ndarray, keys: list[tuple[float, object]], period: float | None = None) -> np.ndarray:
    """Smoothstep interpolation through (beat, value) keys; periodic if period is given."""
    b = np.asarray(b, dtype=np.float64)
    if period:
        b = np.mod(b, period)
    xs = np.array([k[0] for k in keys], dtype=np.float64)
    vals = np.array([np.asarray(k[1], dtype=np.float64) for k in keys])
    i = np.clip(np.searchsorted(xs, b, side="right") - 1, 0, len(xs) - 2)
    t = np.clip((b - xs[i]) / np.maximum(xs[i + 1] - xs[i], 1e-9), 0.0, 1.0)
    s = t * t * (3 - 2 * t)
    if vals.ndim > 1:
        s = s[:, None]
    return vals[i] + (vals[i + 1] - vals[i]) * s


def on_beat(b: np.ndarray, sharp: float = 2.0, period: float = 1.0) -> np.ndarray:
    """1 exactly on each beat, decaying to 0 half-way between beats."""
    return (0.5 + 0.5 * np.cos(2 * np.pi * np.asarray(b) / period)) ** sharp


def arm_q(side: str, elev, az, twist=0.0, n: int = 1) -> np.ndarray:
    """Upper-arm rotation from T-pose: elevation (deg, -90 down .. 90 up), azimuth (deg, 0 side .. 90 front)."""
    sgn = 1.0 if side == "L" else -1.0
    el = np.radians(_arr(elev, n))
    a = np.radians(_arr(az, n))
    d = np.stack([sgn * np.cos(el) * np.cos(a), np.sin(el), np.cos(el) * np.sin(a)], -1)
    rest = np.broadcast_to(np.array([sgn, 0.0, 0.0]), d.shape)
    q = quat.between(rest, d)
    tw = np.radians(_arr(twist, n))
    return quat.mul(q, quat.from_axis_angle(rest, tw * sgn))


def elbow_q(side: str, bend, n: int = 1) -> np.ndarray:
    sgn = 1.0 if side == "L" else -1.0
    return quat.from_axis_angle(np.broadcast_to(np.array([0, 1.0, 0]), (n, 3)), -sgn * np.radians(_arr(bend, n)))


def body_q(lean=0.0, twist=0.0, side=0.0, n: int = 1) -> np.ndarray:
    """lean +forward, twist +toward the body's left, side +bend to the body's left (degrees)."""
    lean, twist, side = (np.radians(_arr(v, n)) for v in (lean, twist, side))
    X = np.broadcast_to(np.array([1.0, 0, 0]), (n, 3))
    Y = np.broadcast_to(np.array([0, 1.0, 0]), (n, 3))
    Z = np.broadcast_to(np.array([0, 0, 1.0]), (n, 3))
    return quat.mul(quat.from_axis_angle(Y, twist), quat.mul(quat.from_axis_angle(Z, -side), quat.from_axis_angle(X, lean)))


def collar_q(side: str, up, n: int = 1) -> np.ndarray:
    sgn = 1.0 if side == "L" else -1.0
    return quat.from_axis_angle(np.broadcast_to(np.array([0, 0, 1.0]), (n, 3)), sgn * np.radians(_arr(up, n)))


@dataclass
class Pose:
    n: int
    root: np.ndarray = None  # (n,3) pelvis offset from home, metres (y relative to soft-knee base)
    yaw: np.ndarray = None  # (n,) degrees, +left
    pelvis: np.ndarray = None
    spine: np.ndarray = None
    neck: np.ndarray = None
    head: np.ndarray = None
    joints: dict = field(default_factory=dict)  # collar_L, arm_L, elbow_L, wrist_L, ... (n,4)
    foot: dict = field(default_factory=dict)  # 'L'/'R' -> (n,3) ankle targets, stage frame
    foot_yaw: dict = field(default_factory=dict)  # degrees
    foot_pitch: dict = field(default_factory=dict)  # degrees, toes down +

    @classmethod
    def neutral(cls, n: int) -> "Pose":
        I = np.tile(quat.IDENTITY, (n, 1))
        p = cls(n=n, root=np.zeros((n, 3)), yaw=np.zeros(n), pelvis=I.copy(), spine=I.copy(), neck=I.copy(), head=I.copy())
        for s in "LR":
            sg = 1.0 if s == "L" else -1.0
            p.joints[f"collar_{s}"] = I.copy()
            p.joints[f"arm_{s}"] = arm_q(s, -72, 8, n=n)
            p.joints[f"elbow_{s}"] = elbow_q(s, 18, n=n)
            p.joints[f"wrist_{s}"] = I.copy()
            p.foot[s] = np.tile([sg * STANCE, smpl.ANKLE_HEIGHT, 0.0], (n, 1))
            p.foot_yaw[s] = np.full(n, sg * 6.0)
            p.foot_pitch[s] = np.zeros(n)
        return p

    def mirrored(self) -> "Pose":
        """Reflect across the body's sagittal plane (swap left/right)."""

        def mq(q):
            return q * np.array([1.0, -1.0, -1.0, 1.0])

        out = Pose(n=self.n, root=self.root * np.array([-1.0, 1, 1]), yaw=-self.yaw, pelvis=mq(self.pelvis),
                   spine=mq(self.spine), neck=mq(self.neck), head=mq(self.head))
        for k, v in self.joints.items():
            part, s = k.rsplit("_", 1)
            out.joints[f"{part}_{'R' if s == 'L' else 'L'}"] = mq(v)
        for s in "LR":
            o = "R" if s == "L" else "L"
            out.foot[o] = self.foot[s] * np.array([-1.0, 1, 1])
            out.foot_yaw[o] = -self.foot_yaw[s]
            out.foot_pitch[o] = self.foot_pitch[s].copy()
        return out

    def slice(self, a: int, b: int) -> "Pose":
        out = Pose(n=b - a, root=self.root[a:b], yaw=self.yaw[a:b], pelvis=self.pelvis[a:b], spine=self.spine[a:b],
                   neck=self.neck[a:b], head=self.head[a:b])
        out.joints = {k: v[a:b] for k, v in self.joints.items()}
        out.foot = {k: v[a:b] for k, v in self.foot.items()}
        out.foot_yaw = {k: v[a:b] for k, v in self.foot_yaw.items()}
        out.foot_pitch = {k: v[a:b] for k, v in self.foot_pitch.items()}
        return out


def blend(a: Pose, b: Pose, w: np.ndarray) -> Pose:
    """w=0 -> a, w=1 -> b."""
    wv = w[:, None]
    dyaw = np.mod(b.yaw - a.yaw + 180.0, 360.0) - 180.0  # shortest way round
    out = Pose(n=a.n, root=a.root * (1 - wv) + b.root * wv, yaw=a.yaw + dyaw * w,
               pelvis=quat.slerp(a.pelvis, b.pelvis, w), spine=quat.slerp(a.spine, b.spine, w),
               neck=quat.slerp(a.neck, b.neck, w), head=quat.slerp(a.head, b.head, w))
    out.joints = {k: quat.slerp(a.joints[k], b.joints[k], w) for k in a.joints}
    out.foot = {k: a.foot[k] * (1 - wv) + b.foot[k] * wv for k in a.foot}
    out.foot_yaw = {k: a.foot_yaw[k] * (1 - w) + b.foot_yaw[k] * w for k in a.foot_yaw}
    out.foot_pitch = {k: a.foot_pitch[k] * (1 - w) + b.foot_pitch[k] * w for k in a.foot_pitch}
    return out


# --------------------------------------------------------------------------- moves
# Each move: f(b, e) -> Pose, b = beats since the move started (float array), e = intensity 0..1.


def _groove_base(b, e, p: Pose):
    n = p.n
    dip = on_beat(b, 1.6)
    p.root[:, 1] = -(0.025 + 0.035 * e) * dip
    p.root[:, 0] = 0.02 * np.sin(np.pi * b)
    p.head = body_q(lean=4 + 6 * e * dip, side=3 * np.sin(np.pi * b), n=n)
    p.spine = body_q(lean=3 + 4 * e * dip, side=-2 * np.sin(np.pi * b), n=n)
    p.pelvis = body_q(side=3 * np.sin(np.pi * b), n=n)
    return dip


def mv_groove(b, e):
    p = Pose.neutral(len(b))
    dip = _groove_base(b, e, p)
    for s, ph in (("L", 0.0), ("R", 1.0)):
        swing = np.sin(np.pi * (b + ph))
        p.joints[f"arm_{s}"] = arm_q(s, -68 + 6 * e * dip, 12 + 14 * e * swing, n=len(b))
        p.joints[f"elbow_{s}"] = elbow_q(s, 35 + 25 * e * dip, n=len(b))
    return p


def mv_sway(b, e):
    n = len(b)
    p = Pose.neutral(n)
    s2 = np.sin(np.pi * b / 2)  # 2 beats each side
    p.root[:, 0] = (0.05 + 0.04 * e) * s2
    p.root[:, 1] = -0.03 * on_beat(b, 1.5) * e
    p.pelvis = body_q(side=-6 * s2, n=n)
    p.spine = body_q(side=8 * s2, lean=3, n=n)
    p.head = body_q(side=6 * s2, n=n)
    for s, sg in (("L", 1), ("R", -1)):
        p.joints[f"arm_{s}"] = arm_q(s, -35 + 20 * e + 12 * sg * s2, 25, n=n)
        p.joints[f"elbow_{s}"] = elbow_q(s, 40 - 15 * sg * s2, n=n)
        p.joints[f"wrist_{s}"] = body_q(side=15 * sg * s2, n=n)
    return p


def mv_step_touch(b, e):
    n = len(b)
    p = Pose.neutral(n)
    w = 0.16 + 0.1 * e
    # 4-beat cycle: step R out (0-1), touch L in (1-2), step L back (2-3), touch R in (3-4)
    rx = track(b, [(0, 0), (0.5, -w), (2, -w), (2.5, 0), (4, 0)], 4)
    p.root[:, 0] = rx
    p.root[:, 1] = -(0.03 + 0.03 * e) * on_beat(b, 1.6)
    lift = 0.06 + 0.05 * e
    fR = track(b, [(0, -STANCE), (0.5, -STANCE - w), (3, -STANCE - w), (3.5, -STANCE), (4, -STANCE)], 4)
    fL = track(b, [(0, STANCE), (1, STANCE), (1.5, STANCE - w), (2.0, STANCE - w), (2.5, STANCE), (4, STANCE)], 4)
    lR = lift * np.clip(np.sin(np.pi * np.clip(np.mod(b, 4) / 0.5, 0, 1)), 0, None) + lift * np.clip(
        np.sin(np.pi * np.clip((np.mod(b, 4) - 3.0) / 0.5, 0, 1)), 0, None)
    lL = lift * np.clip(np.sin(np.pi * np.clip((np.mod(b, 4) - 1.0) / 0.5, 0, 1)), 0, None) + lift * np.clip(
        np.sin(np.pi * np.clip((np.mod(b, 4) - 2.0) / 0.5, 0, 1)), 0, None)
    p.foot["R"][:, 0] = fR
    p.foot["L"][:, 0] = fL
    p.foot["R"][:, 1] += lR
    p.foot["L"][:, 1] += lL
    p.foot_pitch["R"] = 25 * lR / lift
    p.foot_pitch["L"] = 25 * lL / lift
    clap = on_beat(b - 1, 3.0, period=2.0)  # claps on the touches (beats 1 and 3)
    p.spine = body_q(side=-10 * rx / w, lean=4, n=n)
    p.head = body_q(side=8 * rx / w, lean=3 * clap, n=n)
    for s in "LR":
        p.joints[f"arm_{s}"] = arm_q(s, -20 + 10 * clap, 55 + 30 * clap, n=n)
        p.joints[f"elbow_{s}"] = elbow_q(s, 85 - 25 * clap, n=n)
    return p


def mv_clap(b, e):
    n = len(b)
    p = Pose.neutral(n)
    _groove_base(b, e, p)
    clap = on_beat(b - 1, 4.0, period=2.0)
    p.spine = quat.mul(p.spine, body_q(twist=6 * np.sin(np.pi * b / 2), n=n))
    for s in "LR":
        p.joints[f"arm_{s}"] = arm_q(s, -15 + 25 * e * clap, 40 + 45 * clap, n=n)
        p.joints[f"elbow_{s}"] = elbow_q(s, 95 - 30 * clap, n=n)
    return p


def mv_point(b, e):
    n = len(b)
    p = Pose.neutral(n)
    up = track(b, [(0, 1), (0.6, 1), (1.0, 0), (1.6, 0), (2.0, 1)], 2)
    p.root[:, 0] = -0.06 * (up - 0.5) * 2 * (0.5 + e)
    p.root[:, 1] = -0.035 * on_beat(b, 1.6)
    p.pelvis = body_q(side=8 * (up - 0.5), n=n)
    p.spine = body_q(side=-10 * (up - 0.5), twist=10 * (up - 0.5), n=n)
    p.head = body_q(twist=15 * (up - 0.5), side=-6 * (up - 0.5), lean=-6 * up, n=n)
    p.joints["arm_R"] = arm_q("R", -40 + (95 + 20 * e) * up, 25 - 10 * up, n=n)
    p.joints["elbow_R"] = elbow_q("R", 10 + 20 * (1 - up), n=n)
    p.joints["arm_L"] = arm_q("L", -45, -35, n=n)  # hand on hip
    p.joints["elbow_L"] = elbow_q("L", -95, n=n)
    p.joints["wrist_L"] = body_q(side=-30, n=n)
    return p


def mv_shimmy(b, e):
    n = len(b)
    p = Pose.neutral(n)
    sh = np.sin(2 * np.pi * b * 2)  # eighth notes
    p.root[:, 1] = -0.05 - 0.02 * on_beat(b)
    p.spine = body_q(twist=(8 + 8 * e) * sh, lean=8, n=n)
    p.head = body_q(twist=-4 * sh, lean=-4, n=n)
    for s, sg in (("L", 1), ("R", -1)):
        p.joints[f"collar_{s}"] = collar_q(s, 8 * e * sg * sh, n=n)
        p.joints[f"arm_{s}"] = arm_q(s, -50, 20, n=n)
        p.joints[f"elbow_{s}"] = elbow_q(s, 95, n=n)
    for s in "LR":
        p.foot[s][:, 0] *= 1.5
    return p


def mv_kick(b, e):
    n = len(b)
    p = Pose.neutral(n)
    ph = np.mod(b, 4)
    kR = np.clip(np.sin(np.pi * np.clip((ph - 0.5) / 1.0, 0, 1)), 0, None)
    kL = np.clip(np.sin(np.pi * np.clip((ph - 2.5) / 1.0, 0, 1)), 0, None)
    amp = 0.6 + 0.4 * e
    for s, k in (("R", kR), ("L", kL)):
        p.foot[s][:, 2] += 0.32 * amp * k
        p.foot[s][:, 1] += 0.22 * amp * k
        p.foot_pitch[s] = 35 * k
    p.root[:, 1] = -0.035 * on_beat(b, 1.6) - 0.02 * (kR + kL)
    p.root[:, 0] = 0.035 * (kR - kL)
    p.spine = body_q(lean=-6 * (kR + kL), twist=12 * (kL - kR), n=n)
    for s, own, other in (("L", kL, kR), ("R", kR, kL)):
        punch = other
        p.joints[f"arm_{s}"] = arm_q(s, -40 + 50 * punch, 20 + 60 * punch, n=n)
        p.joints[f"elbow_{s}"] = elbow_q(s, 100 - 85 * punch, n=n)
    return p


def mv_arm_wave(b, e):
    n = len(b)
    p = Pose.neutral(n)
    s2 = np.sin(np.pi * b / 2)
    p.root[:, 0] = 0.06 * s2
    p.root[:, 1] = -0.035 * on_beat(b, 1.6)
    p.spine = body_q(side=10 * s2, lean=-4, n=n)
    p.head = body_q(side=6 * s2, lean=-8, n=n)
    for s, sg in (("L", 1), ("R", -1)):
        p.joints[f"arm_{s}"] = arm_q(s, 55 + 15 * e - 18 * sg * s2, 15, n=n)
        p.joints[f"elbow_{s}"] = elbow_q(s, 20 + 15 * sg * s2, n=n)
        p.joints[f"wrist_{s}"] = body_q(side=25 * s2, n=n)
    return p


def mv_hands_up_jump(b, e):
    n = len(b)
    p = Pose.neutral(n)
    ph = np.mod(b, 1.0)
    hop = np.clip(np.sin(np.pi * np.clip((ph - 0.15) / 0.7, 0, 1)), 0, None) * (0.04 + 0.05 * e)
    land = on_beat(b, 4.0)
    p.root[:, 1] = hop - 0.07 * land
    for s in "LR":
        p.foot[s][:, 1] += hop
        p.foot_pitch[s] = 30 * hop / max(1e-6, 0.09)
        p.joints[f"arm_{s}"] = arm_q(s, 50 + 18 * e - 25 * land, 20, n=n)
        p.joints[f"elbow_{s}"] = elbow_q(s, 15 + 40 * land, n=n)
    p.spine = body_q(lean=-5 + 10 * land, n=n)
    p.head = body_q(lean=-12 + 10 * land, n=n)
    return p


def mv_spin(b, e):
    n = len(b)
    p = Pose.neutral(n)
    turn = track(b, [(0, 0), (4, 360), (8, 360)], 8)
    turn = np.where(np.mod(b, 8) >= 4.0, 0.0, turn)  # 360 == 0; keeps blends from unwinding
    p.yaw = turn
    yaw = np.radians(turn)
    spinning = (np.mod(b, 8) < 4.0).astype(float)
    p.root[:, 1] = -0.03 * on_beat(b, 1.6)
    for s, sg in (("L", 1), ("R", -1)):
        bx = sg * STANCE * 0.8
        p.foot[s][:, 0] = bx * np.cos(yaw)
        p.foot[s][:, 2] = -bx * np.sin(yaw)
        lift = spinning * np.clip(np.sin(np.pi * np.mod(b + (0 if s == "L" else 0.5), 1.0)), 0, None) * 0.05
        p.foot[s][:, 1] += lift
        p.foot_yaw[s] = turn
        p.joints[f"arm_{s}"] = arm_q(s, -45 + 25 * e * spinning, 25, n=n)
        p.joints[f"elbow_{s}"] = elbow_q(s, 55, n=n)
    p.head = body_q(lean=-5 * spinning, n=n)
    return p


def mv_heart(b, e):
    n = len(b)
    p = Pose.neutral(n)
    s2 = np.sin(np.pi * b / 2)
    p.root[:, 0] = 0.05 * s2
    p.root[:, 1] = -0.03 * on_beat(b, 1.6)
    p.spine = body_q(side=8 * s2, n=n)
    p.head = body_q(side=12 * s2, lean=-4, n=n)
    for s in "LR":
        p.joints[f"arm_{s}"] = arm_q(s, 62, 25, twist=-80, n=n)
        p.joints[f"elbow_{s}"] = elbow_q(s, 105, n=n)
    return p


def mv_wave_hello(b, e):
    n = len(b)
    p = Pose.neutral(n)
    _groove_base(b, 0.4 * e, p)
    w = np.sin(2 * np.pi * b)
    p.joints["arm_R"] = arm_q("R", 50, 30, twist=-70, n=n)
    p.joints["elbow_R"] = elbow_q("R", 70 + 25 * w, n=n)
    p.head = quat.mul(p.head, body_q(side=-8, n=n))
    return p


def mv_pose_hit(b, e):
    """Strike on the first beat, hold. Used on drops."""
    n = len(b)
    p = Pose.neutral(n)
    hit = np.clip(b / 0.25, 0, 1)
    hit = hit * hit * (3 - 2 * hit)
    p.root[:, 1] = -0.07 * hit
    p.root[:, 0] = 0.06 * hit
    p.foot["R"][:, 0] -= 0.12 * hit
    p.foot["L"][:, 0] += 0.06 * hit
    p.pelvis = body_q(side=-6 * hit, n=n)
    p.spine = body_q(side=10 * hit, twist=-12 * hit, n=n)
    p.head = body_q(twist=-25 * hit, lean=-12 * hit, n=n)
    p.joints["arm_R"] = arm_q("R", -60 + 140 * hit, 20, n=n)
    p.joints["elbow_R"] = elbow_q("R", 10, n=n)
    p.joints["arm_L"] = arm_q("L", -50, -30 * hit, n=n)
    p.joints["elbow_L"] = elbow_q("L", -100 * hit, n=n)
    p.joints["wrist_L"] = body_q(side=-30 * hit, n=n)
    return p


def mv_finish(b, e):
    n = len(b)
    p = Pose.neutral(n)
    k = np.clip(b / 1.0, 0, 1)
    k = k * k * (3 - 2 * k)
    p.root[:, 1] = -0.02 * k
    p.head = body_q(lean=-10 * k, side=8 * k, n=n)
    p.spine = body_q(lean=-4 * k, n=n)
    for s in "LR":
        p.joints[f"arm_{s}"] = arm_q(s, -72 + 100 * k, 8 + 30 * k, n=n)
        p.joints[f"elbow_{s}"] = elbow_q(s, 18, n=n)
    return p


@dataclass(frozen=True)
class Move:
    fn: object
    tier: str  # low | mid | high | special
    cycle: int  # beats per natural cycle
    styles: tuple[str, ...]
    description: str


MOVES: dict[str, Move] = {
    "groove": Move(mv_groove, "low", 2, ("cute", "cool", "energetic"), "knee bounce on every beat, relaxed arm swing, head nods"),
    "sway": Move(mv_sway, "low", 4, ("cute", "cool"), "weight shift side to side over 2 beats, open arms, head tilt"),
    "wave_hello": Move(mv_wave_hello, "low", 2, ("cute",), "groove while waving one hand overhead (intros/outros)"),
    "step_touch": Move(mv_step_touch, "mid", 4, ("cute", "cool", "energetic"), "side step + touch with claps on 2 and 4"),
    "clap": Move(mv_clap, "mid", 2, ("cute", "energetic"), "groove with claps on 2 and 4, torso twist"),
    "point": Move(mv_point, "mid", 2, ("cool", "energetic"), "disco point up/down across the body, hand on hip"),
    "shimmy": Move(mv_shimmy, "mid", 1, ("cool",), "shoulder shimmy on eighth notes, low stance, elbows bent"),
    "kick": Move(mv_kick, "mid", 4, ("cool", "energetic"), "alternating forward kicks with opposite-arm punches"),
    "heart": Move(mv_heart, "mid", 4, ("cute",), "arms make a heart above the head, side sway"),
    "arm_wave": Move(mv_arm_wave, "high", 4, ("cute", "cool", "energetic"), "both arms up, waving side to side with the body"),
    "hands_up_jump": Move(mv_hands_up_jump, "high", 1, ("energetic", "cool", "cute"), "hands up V with small hops, land on the beat"),
    "spin": Move(mv_spin, "high", 8, ("cute", "cool", "energetic"), "full 360 turn over one bar, then a bar of groove"),
    "pose_hit": Move(mv_pose_hit, "special", 2, (), "strike a pose on the beat and hold (used on drops)"),
    "finish": Move(mv_finish, "special", 4, (), "ending pose: arms open, chin up"),
}

STYLES = ("cute", "cool", "energetic")


@dataclass
class Segment:
    start: float  # beat index
    end: float
    move: str
    intensity: float = 0.6
    mirror: bool = False


BEAT_ACCENT = 0.75  # strength of the beat-accent time warp; chosen and tested as pre-registered in
# docs/features/framing-fancam-review.md (largest of 1/0.75/0.5/0.25 with SMPL-joint jerk <= 1.5 x the unwarped dance)


def accent_beats(b: np.ndarray, strength: float = BEAT_ACCENT) -> np.ndarray:
    """Ease the motion into every beat: b - s sin(2 pi b) / (2 pi). The phase speed is (1 - s) on the beat and
    (1 + s) on the half-beat, so the motion's pauses land on the beats. Integer and half-integer beats map to
    themselves: move boundaries and every authored accent stay where they are."""
    b = np.asarray(b, dtype=np.float64)
    return b - strength * np.sin(2 * np.pi * b) / (2 * np.pi)


class BeatClock:
    """Maps seconds <-> fractional beat index using detected beat times (linear extrapolation outside)."""

    def __init__(self, beats: list[float], bpm: float):
        b = np.asarray(beats, dtype=np.float64)
        if len(b) < 2:
            period = 60.0 / (bpm or 120.0)
            b = np.arange(0, 2) * period
        self.b = b
        self.period = float(np.median(np.diff(b)))

    def beat_at(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=np.float64)
        idx = np.interp(t, self.b, np.arange(len(self.b)))
        idx = np.where(t < self.b[0], (t - self.b[0]) / self.period, idx)
        idx = np.where(t > self.b[-1], len(self.b) - 1 + (t - self.b[-1]) / self.period, idx)
        return idx

    def time_at(self, beat: float) -> float:
        if beat < 0:
            return float(self.b[0] + beat * self.period)
        if beat > len(self.b) - 1:
            return float(self.b[-1] + (beat - len(self.b) + 1) * self.period)
        return float(np.interp(beat, np.arange(len(self.b)), self.b))


def plan_choreography(analysis: dict, style: str = "cute", energy: float = 0.6, seed: int = 0) -> list[Segment]:
    """Rule-based default plan: 2-bar phrases, move tier from section energy, pose hits on drops."""
    rng = np.random.default_rng(seed)
    clock = BeatClock(analysis["beats"], analysis.get("bpm", 120))
    nbeats = float(clock.beat_at(analysis["duration"]))
    db_off = int(analysis.get("downbeat_offset", 0))
    beat_energy = np.asarray(analysis.get("beat_energy") or [0.5] * len(analysis["beats"]), dtype=np.float64)
    drops = [float(clock.beat_at(t)) for t in analysis.get("drops", [])]
    style = style if style in STYLES else "cute"

    def pool(tier: str) -> list[str]:
        names = [k for k, m in MOVES.items() if m.tier == tier and style in m.styles]
        return names or [k for k, m in MOVES.items() if m.tier == tier]

    segs: list[Segment] = []
    start = float(db_off)
    while start > 0:
        start -= 4
    first = start + 8 if start < -4 else start
    segs.append(Segment(-1e6, max(first, 0.0) if first > 0 else first, "groove", 0.3))
    cur = segs[-1].end
    prev = "groove"
    mirror = False
    end_beat = nbeats
    while cur < end_beat - 0.5:
        length = 8.0
        if end_beat - cur <= 10:
            segs.append(Segment(cur, cur + max(end_beat - cur - 4, 0), prev if end_beat - cur > 4 else "groove", 0.5))
            segs.append(Segment(segs[-1].end, 1e6, "finish", 0.6))
            break
        lo, hi = int(max(cur, 0)), int(min(cur + length, len(beat_energy)))
        pe = float(beat_energy[lo:hi].mean()) if hi > lo else 0.5
        score = pe + (energy - 0.5) * 0.5
        drop_here = [d for d in drops if cur - 0.5 <= d < cur + length - 0.5]
        if drop_here:
            d = round(drop_here[0])
            if d > cur:
                segs.append(Segment(cur, d, prev, float(np.clip(0.3 + 0.7 * score, 0.2, 1.0)), mirror))
            segs.append(Segment(d, d + 2, "pose_hit", 1.0))
            choice = rng.choice(pool("high"))
            segs.append(Segment(d + 2, d + 2 + 8, str(choice), float(np.clip(0.6 + 0.4 * energy, 0.5, 1.0)), mirror))
            prev, cur, mirror = str(choice), d + 10.0, not mirror
            continue
        tier = "low" if score < 0.38 else ("mid" if score < 0.68 else "high")
        options = [m for m in pool(tier) if m != prev] or pool(tier)
        choice = str(rng.choice(options))
        segs.append(Segment(cur, cur + length, choice, float(np.clip(0.3 + 0.7 * score, 0.2, 1.0)), mirror))
        prev, cur, mirror = choice, cur + length, not mirror
    if segs[-1].move != "finish":
        segs.append(Segment(cur, 1e6, "finish", 0.6))
    return segs


def segments_from_user(choreo: list[dict], clock: BeatClock) -> list[Segment]:
    """Caller-provided plan: [{start (s), move, beats?, intensity?, mirror?}, ...]; gaps become groove."""
    items = sorted(choreo, key=lambda c: float(c.get("start", 0)))
    segs: list[Segment] = []
    cur = -1e6
    for c in items:
        mv = c.get("move", "groove")
        if mv not in MOVES:
            raise ValueError(f"unknown move '{mv}'. Known: {', '.join(MOVES)}")
        s = float(clock.beat_at(float(c.get("start", 0))))
        s = round(s * 2) / 2
        if s > cur + 1e-6:
            segs.append(Segment(cur, s, "groove", 0.4))
        e = s + float(c.get("beats", MOVES[mv].cycle * max(1, 8 // MOVES[mv].cycle)))
        segs.append(Segment(s, e, mv, float(c.get("intensity", 0.7)), bool(c.get("mirror", False))))
        cur = e
    segs.append(Segment(cur, 1e6, "groove", 0.4))
    return segs


def render_segments(segs: list[Segment], beat_idx: np.ndarray, blend_beats: float = 0.5) -> Pose:
    n = len(beat_idx)
    out = None
    for i, s in enumerate(segs):
        fn = MOVES[s.move].fn
        lo = s.start - blend_beats
        hi = s.end + blend_beats
        sel = np.where((beat_idx >= lo) & (beat_idx < hi))[0]
        if len(sel) == 0:
            continue
        local_b = beat_idx[sel] - (s.start if s.start > -1e5 else np.floor(beat_idx[0]))
        p = fn(local_b, float(s.intensity))
        if s.mirror:
            p = p.mirrored()
        if out is None:
            out = Pose.neutral(n)
            full = np.zeros(n, dtype=bool)
        # weight: ramp in over [start-bb, start+bb], ramp out over [end-bb, end+bb]
        bb = blend_beats if s.move != "pose_hit" else 0.25
        t = beat_idx[sel]
        w_in = np.clip((t - (s.start - bb)) / (2 * bb), 0, 1) if s.start > -1e5 else np.ones(len(sel))
        w = w_in * w_in * (3 - 2 * w_in)
        cur = out.slice(0, n)
        sub = cur.slice(sel[0], sel[-1] + 1)
        idx = sel - sel[0]
        base = Pose(n=len(sel), root=sub.root[idx], yaw=sub.yaw[idx], pelvis=sub.pelvis[idx], spine=sub.spine[idx],
                    neck=sub.neck[idx], head=sub.head[idx])
        base.joints = {k: v[idx] for k, v in sub.joints.items()}
        base.foot = {k: v[idx] for k, v in sub.foot.items()}
        base.foot_yaw = {k: v[idx] for k, v in sub.foot_yaw.items()}
        base.foot_pitch = {k: v[idx] for k, v in sub.foot_pitch.items()}
        w = np.where(full[sel], w, 1.0)  # nothing to blend from yet
        mixed = blend(base, p, w)
        out.root[sel] = mixed.root
        out.yaw[sel] = mixed.yaw
        out.pelvis[sel] = mixed.pelvis
        out.spine[sel] = mixed.spine
        out.neck[sel] = mixed.neck
        out.head[sel] = mixed.head
        for k in out.joints:
            out.joints[k][sel] = mixed.joints[k]
        for k in out.foot:
            out.foot[k][sel] = mixed.foot[k]
            out.foot_yaw[k][sel] = mixed.foot_yaw[k]
            out.foot_pitch[k][sel] = mixed.foot_pitch[k]
        full[sel] = True
    return out


def _leg_ik(hip, target, pole, R_pelvisW, foot_rot):
    """Two-bone IK in SMPL space. Returns (hip local, knee local, ankle local)."""
    n = len(hip)
    d0 = smpl.OFFSETS[4] / np.linalg.norm(smpl.OFFSETS[4])
    e0 = smpl.OFFSETS[7] / np.linalg.norm(smpl.OFFSETS[7])
    l1, l2 = smpl.THIGH, smpl.SHIN
    v = target - hip
    D = np.linalg.norm(v, axis=1)
    u = v / np.maximum(D, 1e-9)[:, None]
    D = np.clip(D, abs(l1 - l2) + 1e-3, (l1 + l2) * 0.9999)
    cos_a = np.clip((l1 ** 2 + D ** 2 - l2 ** 2) / (2 * l1 * D), -1, 1)
    alpha = np.arccos(cos_a)
    p = pole - np.sum(pole * u, axis=1, keepdims=True) * u
    p = p / np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-9)
    d1 = np.cos(alpha)[:, None] * u + np.sin(alpha)[:, None] * p
    knee = hip + l1 * d1
    tgt = hip + u * D[:, None]
    e1 = tgt - knee
    e1 = e1 / np.linalg.norm(e1, axis=1, keepdims=True)
    a1 = np.cross(p, d1)
    a1 = a1 / np.maximum(np.linalg.norm(a1, axis=1, keepdims=True), 1e-9)
    a0 = np.array([1.0, 0, 0]) - np.dot([1.0, 0, 0], d0) * d0
    a0 = a0 / np.linalg.norm(a0)
    M0 = np.stack([a0, d0, np.cross(a0, d0)], axis=-1)
    M1 = np.stack([a1, d1, np.cross(a1, d1)], axis=-1)
    R_hipW = quat.from_matrix(M1 @ M0.T)
    e1_local = quat.rotate(quat.conj(R_hipW), e1)
    R_knee = quat.between(np.broadcast_to(e0, (n, 3)), e1_local)
    hip_local = quat.mul(quat.conj(R_pelvisW), R_hipW)
    R_kneeW = quat.mul(R_hipW, R_knee)
    ankle_local = quat.mul(quat.conj(R_kneeW), foot_rot)
    return hip_local, R_knee, ankle_local


def pose_to_smpl(p: Pose) -> tuple[np.ndarray, np.ndarray]:
    n = p.n
    J = smpl.J
    local = np.tile(quat.IDENTITY, (n, 24, 1))
    Y = np.broadcast_to(np.array([0, 1.0, 0]), (n, 3))
    yawq = quat.from_axis_angle(Y, np.radians(p.yaw))
    R_pel = quat.mul(yawq, p.pelvis)
    local[:, J["pelvis"]] = R_pel
    third = quat.scale_angle(p.spine, 1.0 / 3.0)
    for j in ("spine1", "spine2", "spine3"):
        local[:, J[j]] = third
    local[:, J["neck"]] = p.neck
    local[:, J["head"]] = p.head
    for s, lo in (("L", "l"), ("R", "r")):
        local[:, J[f"{lo}_collar"]] = p.joints[f"collar_{s}"]
        local[:, J[f"{lo}_shoulder"]] = p.joints[f"arm_{s}"]
        local[:, J[f"{lo}_elbow"]] = p.joints[f"elbow_{s}"]
        local[:, J[f"{lo}_wrist"]] = p.joints[f"wrist_{s}"]

    trans = p.root.copy()
    trans[:, 1] += smpl.STAND_PELVIS - BASE_DIP
    # lower the pelvis where a foot target would be out of reach
    need = np.zeros(n)
    for s, hj in (("L", 1), ("R", 2)):
        hip = trans + quat.rotate(R_pel, np.broadcast_to(smpl.OFFSETS[hj], (n, 3)))
        v = hip - p.foot[s]
        r2 = v[:, 0] ** 2 + v[:, 2] ** 2
        vy_max = np.sqrt(np.maximum((0.985 * smpl.LEG) ** 2 - r2, 0))
        need = np.maximum(need, v[:, 1] - vy_max)
    need = gaussian_filter1d(np.maximum(need, 0), 1.0)
    trans[:, 1] -= need

    for s, lo, hj in (("L", "l", 1), ("R", "r", 2)):
        hip = trans + quat.rotate(R_pel, np.broadcast_to(smpl.OFFSETS[hj], (n, 3)))
        fy = np.radians(p.foot_yaw[s])
        sg = 1.0 if s == "L" else -1.0
        facing = np.stack([np.sin(fy), np.zeros(n), np.cos(fy)], -1)
        body_fwd = quat.rotate(R_pel, np.broadcast_to(np.array([0, 0, 1.0]), (n, 3)))
        pole = facing + body_fwd + np.array([sg * 0.25, 0, 0])
        foot_rot = quat.mul(
            quat.from_axis_angle(Y, fy),
            quat.from_axis_angle(np.broadcast_to(np.array([1.0, 0, 0]), (n, 3)), np.radians(p.foot_pitch[s])),
        )
        h, k, a = _leg_ik(hip, p.foot[s], pole, R_pel, foot_rot)
        local[:, J[f"{lo}_hip"]] = h
        local[:, J[f"{lo}_knee"]] = k
        local[:, J[f"{lo}_ankle"]] = a
    return quat.normalize(local), trans


def generate(analysis: dict, style: str = "cute", energy: float = 0.6, seed: int = 0,
             choreography: list[dict] | None = None, fps: float = 30.0,
             start: float = 0.0, duration: float | None = None) -> tuple[np.ndarray, np.ndarray, list[Segment]]:
    """Song analysis -> (SMPL local quats (N,24,4), trans (N,3), plan)."""
    clock = BeatClock(analysis["beats"], analysis.get("bpm", 120))
    total = float(analysis["duration"])
    end = total if duration is None else min(total, start + duration)
    n = int(np.ceil((end - start) * fps)) + 1
    t = start + np.arange(n) / fps
    beat_idx = accent_beats(clock.beat_at(t))
    if choreography:
        segs = segments_from_user(choreography, clock)
    else:
        segs = plan_choreography(analysis, style=style, energy=energy, seed=seed)
    pose = render_segments(segs, beat_idx)
    local, trans = pose_to_smpl(pose)
    return local, trans, segs
