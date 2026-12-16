"""Rule-based MMD camera work (camera.vmd) from song structure + the dancer's own motion.

The camera tracks a smoothed blend of 頭 and 上半身 (taken from FK of the
dance on the actual model) and is cut into shots on downbeats:
  wide / medium / close framing, slow orbits, dolly-ins, low "hero" angles,
  a punch-in cut on every drop, faster cutting in high-energy sections and
  closer framing while the vocal is active. Callers can pass their own shot
  list instead. Output is a standard MMD camera VMD (tested in MMD Tools for
  Blender only); the same file drives odoru's renderer.

Framing promises. When the Track carries per-frame body points (head-top, hand tips, toe tips, ...), every
shot type promises a set of points and a per-frame solver keeps them inside the frame with a margin
(the standard keep-targets-in-frame idea of Cinemachine's group framing and through-the-lens camera control):

  wide, full, low_hero, high : head-top and both toe tips
  medium                     : head-top, hips, and any hand raised above its shoulder
  close                      : the face (head-top and 頭); hands may leave the frame
  fancam                     : head-top, both toe tips and both hand tips, one uncut take

For a fixed camera orientation the "keep these points inside the frustum" constraints are linear in the
camera position, so the closest feasible camera and the feasible window for the frame centre are found
exactly per frame. The shot style (distance, head/hips blend, orbit, dolly) is kept wherever it is feasible.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from .dance.procedural import BeatClock
from .vmd import EASE_IN_OUT, LINEAR, CameraKey, Motion, camera_interp

SHOTS = {
    # name: (frame height as fraction of model height, target blend head->hips (0 head, 1 hips), elevation deg)
    "wide": (1.3, 0.62, 4.0),
    "full": (1.1, 0.55, 2.0),
    "medium": (0.78, 0.32, 3.0),
    "close": (0.5, 0.08, 1.0),
    "low_hero": (1.0, 0.45, -14.0),
    "high": (1.15, 0.5, 24.0),
}

FULL_BODY = ("head_top", "toe_L", "toe_R")
SHOT_PROMISES: dict[str, tuple[str, ...]] = {
    "wide": FULL_BODY, "full": FULL_BODY, "low_hero": FULL_BODY, "high": FULL_BODY,
    "medium": ("head_top", "hips", "hand_L", "hand_R"),  # hands only while raised above the shoulder
    "close": ("head_top", "head"),
    "fancam": ("head_top", "toe_L", "toe_R", "hand_L", "hand_R"),
}
# safety margin between promised points and the frame edge, as a fraction of the half-frame (NDC units)
SHOT_MARGIN = {"wide": 0.08, "full": 0.08, "low_hero": 0.08, "high": 0.08, "medium": 0.06, "close": 0.06,
               "fancam": 0.08}

FANCAM_MAX_DEG_PER_S = 12.0  # cap on the camera's angular speed in the fancam take
FLOOR_CLEARANCE = 0.1  # the camera eye stays this many model heights above the floor (y = 0 or the lowest toe)


# ----------------------------------------------------------------------------- MMD camera model
def _rx(a):
    c, s = np.cos(a), np.sin(a)
    z, o = np.zeros_like(a), np.ones_like(a)
    return np.stack([np.stack([o, z, z], -1), np.stack([z, c, -s], -1), np.stack([z, s, c], -1)], -2)


def _ry(a):
    c, s = np.cos(a), np.sin(a)
    z, o = np.zeros_like(a), np.ones_like(a)
    return np.stack([np.stack([c, z, s], -1), np.stack([z, o, z], -1), np.stack([-s, z, c], -1)], -2)


def _rz(a):
    c, s = np.cos(a), np.sin(a)
    z, o = np.zeros_like(a), np.ones_like(a)
    return np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2)


def camera_basis(target, distance, rot):
    """VMD camera params -> (eye, right, up, forward), each (..., 3) in MMD coordinates.

    Matches MMD Tools' import: the look-at empty gets location (x, z, y) and Euler (rx, rz, ry) in Blender
    axes with rotation order YXZ; the camera sits at the empty's local (0, distance, 0) looking along +Y with
    +Z up. So positive yaw puts the camera on the dancer's left (+X), positive stored rx puts it below.
    """
    target = np.asarray(target, float)
    rot = np.asarray(rot, float)
    R = _rz(rot[..., 1]) @ _rx(rot[..., 0]) @ _ry(rot[..., 2])
    sw = [0, 2, 1]  # Blender (x, y, z) <-> MMD (x, z, y)
    right, fwd, up = R[..., :, 0][..., sw], R[..., :, 1][..., sw], R[..., :, 2][..., sw]
    eye = target + np.asarray(distance, float)[..., None] * fwd
    return eye, right, up, fwd


def project(points, eye, right, up, fwd, fov_deg, aspect: float) -> np.ndarray:
    """World points (n,k,3) -> (n,k,3): x right and y up in [-1, 1] inside the frame, z = depth (> 0 in front)."""
    v = np.asarray(points, float) - eye[:, None]
    depth = np.einsum("nkc,nc->nk", v, fwd)
    th = np.tan(np.radians(np.asarray(fov_deg, float)) / 2)[:, None]
    safe = np.where(np.abs(depth) < 1e-6, 1e-6, depth)
    x = np.einsum("nkc,nc->nk", v, right) / (safe * th * aspect)
    y = np.einsum("nkc,nc->nk", v, up) / (safe * th)
    return np.stack([x, y, depth], -1)


def in_frame(ndc: np.ndarray, margin: float = 0.0) -> np.ndarray:
    lim = 1.0 - margin
    return (np.abs(ndc[..., 0]) <= lim) & (np.abs(ndc[..., 1]) <= lim) & (ndc[..., 2] > 0)


def promised(points: dict[str, np.ndarray], kind: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Names, positions (n,K,3) and an active mask (n,K) of the body points a shot type promises to frame.

    Medium shots promise a hand only on frames where it is above its shoulder (腕)."""
    names = [k for k in SHOT_PROMISES.get(kind, FULL_BODY) if k in points]
    if not names:
        return [], np.zeros((0, 0, 3)), np.zeros((0, 0), bool)
    P = np.stack([points[k] for k in names], 1)
    M = np.ones(P.shape[:2], bool)
    if kind == "medium":
        for j, k in enumerate(names):
            if k.startswith("hand_"):
                sh = points.get(f"shoulder_{k[-1]}", points.get("neck"))
                M[:, j] = P[:, j, 1] > sh[:, 1] if sh is not None else False
    return names, P, M


# ----------------------------------------------------------------------------- tracking
class Track:
    """Dancer track for the camera. head/hips: (n,3) world positions (smoothed here). points (optional): per-frame
    world positions (n,3) keyed head_top, head, hips, hand_L/R, toe_L/R, shoulder_L/R, ... from FK; with them the
    camera keeps each shot's promised points in frame."""

    def __init__(self, head: np.ndarray, hips: np.ndarray, height: float, fps: float = 30.0,
                 points: dict[str, np.ndarray] | None = None):
        self.head = gaussian_filter1d(head, 6, axis=0)
        self.hips = gaussian_filter1d(hips, 9, axis=0)
        self.height = height
        self.fps = fps
        self.points = {k: np.asarray(v, dtype=np.float64) for k, v in (points or {}).items()}

    def target(self, f: int, blend: float) -> np.ndarray:
        f = int(np.clip(f, 0, len(self.head) - 1))
        p = self.head[f] * (1 - blend) + self.hips[f] * blend
        return p


def _distance(frame_h: float, fov: float, aspect: float) -> float:
    vfov = math.radians(fov)
    # portrait frames are width-limited for wide shots; widen a bit when aspect < 1
    need_h = frame_h if aspect >= 1 else frame_h * max(1.0, 0.62 / aspect * 0.9)
    return need_h / (2 * math.tan(vfov / 2))


# ----------------------------------------------------------------------------- shot planning
def plan_shots(analysis: dict, n_frames: int, fps: float = 30.0, start: float = 0.0, seed: int = 0,
               vocal_activity: np.ndarray | None = None, style: str = "dynamic") -> list[dict]:
    rng = np.random.default_rng(seed + 3)
    clock = BeatClock(analysis["beats"], analysis.get("bpm", 120))
    bar_s = 4 * clock.period
    downbeats = [t - start for t in analysis.get("downbeats", []) if t - start >= 0]
    drops = [t - start for t in analysis.get("drops", []) if 0 <= t - start]
    energy = np.asarray(analysis.get("beat_energy") or [0.5], dtype=float)
    beats = np.asarray(analysis["beats"]) - start
    dur = n_frames / fps
    shots = []
    t = 0.0
    last = None
    calm = style == "calm"
    while t < dur - 0.2:
        be = energy[(beats >= t) & (beats < t + 2 * bar_s)]
        e = float(be.mean()) if len(be) else 0.5
        if any(abs(d - t) < 0.3 for d in drops):
            # punch-in on the drop: close for half a bar, then pull out low and orbit
            shots.append({"start": t, "end": t + bar_s * 0.5, "shot": "close", "move": "push", "energy": 1.0})
            shots.append({"start": t + bar_s * 0.5, "end": t + bar_s * 2.0, "shot": "low_hero", "move": "orbit", "energy": 1.0})
            t, last = t + bar_s * 2.0, "low_hero"
            continue
        bars = 2 if (e > 0.4 and not calm) or t < bar_s * 0.5 else 4
        length = bars * bar_s
        nxt = [d for d in drops if t + 0.3 < d < t + length]
        if nxt:  # end this shot exactly on the drop
            length = nxt[0] - t
        elif downbeats:  # a take that starts mid-bar must still cut on a downbeat
            end = min(downbeats, key=lambda x: abs(x - (t + length)))
            if abs(end - (t + length)) <= 0.5 * bar_s and end - t > 0.5 * bar_s:
                length = end - t
        vocal = False
        if vocal_activity is not None and len(vocal_activity):
            a, b = int(t * fps), int(min(n_frames, (t + length) * fps))
            vocal = b > a and float(np.mean(vocal_activity[a:b])) > 0.25
        if t < bar_s * 0.5:
            kind, move = "wide", "dolly_in"
        elif nxt:
            kind, move = ("medium" if last != "medium" else "full"), "dolly_in"
        elif vocal and rng.random() < 0.65:
            kind, move = ("close" if rng.random() < 0.5 else "medium"), ("orbit" if rng.random() < 0.5 else "drift")
        elif e > 0.66 and not calm:
            kind = str(rng.choice(["full", "low_hero", "medium", "high"]))
            move = str(rng.choice(["orbit", "dolly_in", "dolly_out"]))
        else:
            kind = str(rng.choice(["wide", "full", "medium"]))
            move = str(rng.choice(["orbit", "drift", "dolly_in"]))
        if kind == last:
            kind = "full" if kind != "full" else "medium"
        shots.append({"start": t, "end": min(dur, t + length), "shot": kind, "move": move, "energy": e})
        t += length
        last = kind
    # snap starts to the nearest downbeat (cuts on the one)
    if downbeats:
        for s in shots[1:]:
            d = min(downbeats, key=lambda x: abs(x - s["start"]))
            if abs(d - s["start"]) < 0.25 * bar_s:
                s["start"] = d
        for a, b in zip(shots[:-1], shots[1:]):
            a["end"] = b["start"]
    shots[-1]["end"] = dur
    while len(shots) > 1 and shots[-1]["end"] - shots[-1]["start"] < 0.75 * bar_s:
        shots[-2]["end"] = shots[-1]["end"]
        shots.pop()
    return [s for s in shots if s["end"] - s["start"] > 0.15]


# ----------------------------------------------------------------------------- framing solver
def _fit_camera(Q: np.ndarray, a: float, b: float, pref: np.ndarray, center_y: bool) -> np.ndarray:
    """Camera position (cx, cy, cz) in camera-aligned coordinates (x right, y up, z forward) framing points Q (k,3).

    Constraints |x_i - cx| <= a (z_i - cz) and |y_i - cy| <= b (z_i - cz) are linear, so the closest feasible
    depth is min over the two axes of (min_i(z_i - x_i/a) + min_i(z_i + x_i/a)) / 2. The preferred position is
    kept when feasible; otherwise the camera backs off to that depth and the centre is clamped into the window.
    """
    x, y, z = Q[:, 0], Q[:, 1], Q[:, 2]
    cz_x = 0.5 * (np.min(z - x / a) + np.min(z + x / a))
    cz_y = 0.5 * (np.min(z - y / b) + np.min(z + y / b))
    cz = min(float(pref[2]), float(cz_x), float(cz_y))
    lo_x, hi_x = np.max(x - a * (z - cz)), np.min(x + a * (z - cz))
    lo_y, hi_y = np.max(y - b * (z - cz)), np.min(y + b * (z - cz))
    cx = float(np.clip(pref[0], lo_x, max(lo_x, hi_x)))
    cy = 0.5 * (lo_y + hi_y) if center_y else float(np.clip(pref[1], lo_y, max(lo_y, hi_y)))
    return np.array([cx, cy, cz])


def _pullback(Q: np.ndarray, c: np.ndarray, a: float, b: float) -> float:
    """How far a camera at c (camera-aligned coords) must back off along its view axis to frame all of Q."""
    need = np.minimum(Q[:, 2] - np.abs(Q[:, 0] - c[0]) / a, Q[:, 2] - np.abs(Q[:, 1] - c[1]) / b)
    return float(max(0.0, c[2] - need.min()))


def solve_framing(points: dict[str, np.ndarray], kind: str, frames: np.ndarray, rot: np.ndarray, fov: np.ndarray,
                  aspect: float, pref_eye: np.ndarray, look: np.ndarray, window: int = 8, smooth: float = 2.5,
                  margin: float | None = None, center_y: bool | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame camera for one shot: VMD (target (L,3), distance (L,)) for the given per-frame rotations.

    frames (L,) absolute frame numbers; rot (L,3) VMD rotations; fov (L,) degrees; pref_eye (L,3) the camera
    position the shot style would use; look (L,3) the point the style looks at (sets the orbit distance).
    The promised points of frames f-window..f+window are framed together, so the camera does not twitch.
    """
    names, P, M = promised(points, kind)
    L = len(frames)
    _, right, up, fwd = camera_basis(np.zeros((L, 3)), np.zeros(L), rot)
    if not names:
        d = np.maximum(np.einsum("lc,lc->l", look - pref_eye, fwd), 1.0)
        return pref_eye + d[:, None] * fwd, -d
    m = SHOT_MARGIN.get(kind, 0.06) if margin is None else margin
    center_y = (kind in ("wide", "full", "low_hero", "high", "fancam")) if center_y is None else center_y
    th = np.tan(np.radians(np.asarray(fov, float)) / 2)
    Pf, Mf = P[frames], M[frames]
    C = np.empty((L, 3))
    for i in range(L):
        j0, j1 = max(0, i - window), min(L, i + window + 1)
        Qw = Pf[j0:j1][Mf[j0:j1]]
        if len(Qw) == 0:
            C[i] = pref_eye[i]
            continue
        B = np.stack([right[i], up[i], fwd[i]])
        c = _fit_camera(Qw @ B.T, th[i] * aspect * (1 - m), th[i] * (1 - m), B @ pref_eye[i], center_y)
        C[i] = B.T @ c
    if L > 3 and smooth > 0:
        C = gaussian_filter1d(C, smooth, axis=0, mode="nearest")
    # the smoothed path may graze an edge: back off along the view axis where needed (never closer)
    pull = np.zeros(L)
    for i in range(L):
        Qi = Pf[i][Mf[i]]
        if len(Qi):
            B = np.stack([right[i], up[i], fwd[i]])
            pull[i] = _pullback(Qi @ B.T, B @ C[i], th[i] * aspect * (1 - 0.5 * m), th[i] * (1 - 0.5 * m))
    if pull.max() > 0:
        pull = gaussian_filter1d(maximum_filter1d(pull, 2 * window + 1), 2.0, mode="nearest") * 1.05
        C = C - pull[:, None] * fwd
    d = np.maximum(np.einsum("lc,lc->l", look - C, fwd), 1.0)
    return C + d[:, None] * fwd, -d


# ----------------------------------------------------------------------------- MV cuts
def make_camera(track: Track, shots: list[dict], n_frames: int, fps: float = 30.0, aspect: float = 9 / 16,
                fov: int = 30, seed: int = 0, key_every: int = 4) -> tuple[Motion, list[dict]]:
    rng = np.random.default_rng(seed + 11)
    m = Motion(model_name="カメラ・照明")
    H = track.height
    yaw_side = 1.0
    used = []
    for si, s in enumerate(shots):
        f0 = int(round(s["start"] * fps))
        f1 = max(f0 + 1, int(round(s["end"] * fps)) - 1)
        f1 = min(f1, n_frames - 1)
        if f0 >= n_frames:
            break
        kind = s.get("shot", "full")
        frame_h, blend, elev = SHOTS.get(kind, SHOTS["full"])
        shot_fov = int(s.get("fov") or (24 if kind == "close" else fov))
        base_yaw = float(s.get("yaw", rng.uniform(-35, 35)))
        elev = float(s.get("elevation", elev))
        move = s.get("move", "drift")
        zoom = float(s.get("zoom", 1.0))
        dist0 = _distance(frame_h * H, shot_fov, aspect) * zoom
        sweep = {"orbit": 38.0 * yaw_side, "drift": 10.0 * yaw_side}.get(move, 0.0)
        d_scale = {"dolly_in": (1.18, 0.88), "dolly_out": (0.88, 1.15), "push": (1.25, 0.95)}.get(move, (1.0, 1.0))
        yaw_side = -yaw_side
        frames = list(range(f0, f1 + 1, key_every))
        if frames[-1] != f1:
            frames.append(f1)
        u = (np.arange(f0, f1 + 1) - f0) / max(f1 - f0, 1)
        ue = u * u * (3 - 2 * u)
        yaw = np.radians(base_yaw + sweep * (ue - 0.5))
        dist = dist0 * (d_scale[0] + (d_scale[1] - d_scale[0]) * ue)
        tgt = np.stack([track.target(f, blend) for f in range(f0, f1 + 1)])
        # VMD camera: rotation x is stored negated (positive = camera below looking up)
        rot = np.stack([np.full(len(u), -math.radians(elev)), yaw, np.zeros(len(u))], -1)
        if track.points:
            look, pull = tgt, dist
            floor = min(0.0, min(float(track.points[k][:, 1].min()) for k in ("toe_L", "toe_R") if k in track.points)
                        if any(k in track.points for k in ("toe_L", "toe_R")) else 0.0)
            while True:
                rot[:, 0] = -math.radians(elev)
                _, _, _, fwd = camera_basis(look, -pull, rot)
                tgt, neg_d = solve_framing(track.points, kind, np.arange(f0, f1 + 1), rot, np.full(len(u), shot_fov),
                                           aspect, look - pull[:, None] * fwd, look)
                eye_y = (tgt + neg_d[:, None] * fwd)[:, 1]
                # backing a low-angle camera off along its view axis lowers it: never go under the stage floor,
                # tilt up less instead (the floor would hide the feet even though they are inside the frustum)
                if elev >= 0 or eye_y.min() >= floor + FLOOR_CLEARANCE * H:
                    break
                elev = min(0.0, elev + 2.0)
            dist = -neg_d
        for k, f in enumerate(frames):
            i = f - f0
            interp = camera_interp({k_: EASE_IN_OUT for k_ in "xyzrdv"}) if k == 0 else camera_interp()
            m.cameras.append(CameraKey(frame=int(f), distance=-float(dist[i]), position=tuple(float(x) for x in tgt[i]),
                                       rotation=tuple(float(x) for x in rot[i]), fov=shot_fov, interp=interp))
        used.append({"start_s": round(s["start"], 3), "end_s": round(s["end"], 3), "shot": s.get("shot"), "move": move,
                     "yaw_deg": round(base_yaw, 1), "elevation_deg": round(elev, 1)})
    # MMD cut = keys on consecutive frames; the importer turns 1-frame gaps into constant steps
    m.cameras.sort(key=lambda k: k.frame)
    dedup: dict[int, CameraKey] = {}
    for k in m.cameras:
        dedup[k.frame] = k
    m.cameras = list(dedup.values())
    return m, used


# ----------------------------------------------------------------------------- fancam
def _drift(t: np.ndarray, rng: np.random.Generator, amp_deg: float, freqs: tuple[float, ...]) -> np.ndarray:
    """Seeded low-frequency sway: a sum of sines with random phases, at most amp_deg."""
    x = np.zeros_like(t)
    for f in freqs:
        x += np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)) / len(freqs)
    return amp_deg * x


def _limit_rate(x: np.ndarray, max_step: float) -> np.ndarray:
    out = x.copy()
    for i in range(1, len(out)):
        out[i] = out[i - 1] + np.clip(out[i] - out[i - 1], -max_step, max_step)
    return out


def make_fancam(track: Track, n_frames: int, fps: float = 30.0, aspect: float = 9 / 16, fov: int = 30, seed: int = 0,
                energy: np.ndarray | None = None, key_every: int = 2,
                max_deg_per_s: float = FANCAM_MAX_DEG_PER_S) -> tuple[Motion, list[dict]]:
    """직캠-style take: one uncut shot from the audience that keeps the whole body (head-top, toe tips, hand tips)
    in frame, pushes in slowly while the music is loud and pulls out while it is quiet (energy 0..1 per frame),
    with seeded handheld drift (yaw, pitch, roll) whose angular speed is capped at max_deg_per_s. The camera
    follows the dancer by moving with her smoothed centre, not by panning. Needs a Track with body points."""
    if not track.points:
        raise ValueError("fancam needs a Track with body points (head_top, toe_L/R, hand_L/R)")
    rng = np.random.default_rng(seed + 29)
    n = n_frames
    t = np.arange(n) / fps
    yaw0, elev0 = rng.uniform(-10.0, 10.0), rng.uniform(-5.0, -1.0)  # audience eye line, a little below the stage
    yaw = yaw0 + _drift(t, rng, 1.6, (0.09, 0.17, 0.31))
    elev = elev0 + _drift(t, rng, 0.9, (0.07, 0.21, 0.37))
    roll = _drift(t, rng, 1.2, (0.05, 0.13, 0.29))
    step = max_deg_per_s / fps / math.sqrt(3.0)  # per-axis cap so the combined rate stays under the limit
    yaw, elev, roll = (_limit_rate(v, step) for v in (yaw, elev, roll))
    rot = np.stack([np.radians(-elev), np.radians(yaw), np.radians(roll)], -1)
    fovs = np.full(n, float(fov))
    e = np.full(n, 0.5) if energy is None else np.clip(np.asarray(energy, float)[:n], 0, 1)
    if len(e) < n:
        e = np.concatenate([e, np.full(n - len(e), e[-1] if len(e) else 0.5)])
    e = gaussian_filter1d(e, 1.5 * fps, mode="nearest")
    # tightest whole-body framing first, then back off by an energy-dependent slack (loud = closer)
    frames = np.arange(n)
    look = np.stack([track.target(f, 0.5) for f in frames])
    _, _, _, fwd = camera_basis(look, np.zeros(n), rot)
    # a preferred eye far in front of the dancer makes the solver return the closest feasible camera
    tight_tgt, tight_d = solve_framing(track.points, "fancam", frames, rot, fovs, aspect, look + 1000.0 * fwd, look,
                                       window=15, smooth=0.0)
    tight_eye = tight_tgt + tight_d[:, None] * fwd
    req = np.einsum("lc,lc->l", look - tight_eye, fwd)  # how far the tightest camera stands from the body centre
    # base framing = the widest pose within +-2 s (steady, like an operator who knows the routine), then the music
    # energy sets the push (loud, x1.04) or pull (quiet, x1.34); the second solve still enforces the frame edges
    req = gaussian_filter1d(maximum_filter1d(req, int(4 * fps)), fps, mode="nearest")
    slack = 1.04 + 0.30 * (1.0 - e)
    tgt, neg_d = solve_framing(track.points, "fancam", frames, rot, fovs, aspect, look - (req * slack)[:, None] * fwd,
                               look, window=15, smooth=6.0)
    m = Motion(model_name="カメラ・照明")
    keys = list(range(0, n, key_every))
    if keys[-1] != n - 1:
        if n - 1 - keys[-1] < 2:  # keys on consecutive frames would read as a cut in MMD
            keys[-1] = n - 1
        else:
            keys.append(n - 1)
    for f in keys:
        m.cameras.append(CameraKey(frame=int(f), distance=float(neg_d[f]), position=tuple(float(x) for x in tgt[f]),
                                   rotation=tuple(float(x) for x in rot[f]), fov=int(fov), interp=camera_interp()))
    used = [{"start_s": 0.0, "end_s": round(n / fps, 3), "shot": "fancam", "move": "handheld",
             "yaw_deg": round(float(yaw0), 1), "elevation_deg": round(float(elev0), 1),
             "max_deg_per_s": max_deg_per_s}]
    return m, used


__all__ = ["make_camera", "make_fancam", "plan_shots", "solve_framing", "promised", "camera_basis", "project",
           "in_frame", "Track", "SHOTS", "SHOT_PROMISES", "SHOT_MARGIN", "FULL_BODY", "LINEAR"]
