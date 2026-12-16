"""Rule-based MMD camera work (camera.vmd) from song structure + the dancer's own motion.

The camera tracks a smoothed blend of 頭 and 上半身 (taken from FK of the
dance on the actual model) and is cut into shots on downbeats:
  wide / medium / close framing, slow orbits, dolly-ins, low "hero" angles,
  a punch-in cut on every drop, faster cutting in high-energy sections and
  closer framing while the vocal is active. Callers can pass their own shot
  list instead. Output is a standard MMD camera VMD (works in MMD/MMM/
  mmd_tools); the same file drives odoru's renderer.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter1d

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


class Track:
    def __init__(self, head: np.ndarray, hips: np.ndarray, height: float, fps: float = 30.0):
        self.head = gaussian_filter1d(head, 6, axis=0)
        self.hips = gaussian_filter1d(hips, 9, axis=0)
        self.height = height
        self.fps = fps

    def target(self, f: int, blend: float) -> np.ndarray:
        f = int(np.clip(f, 0, len(self.head) - 1))
        p = self.head[f] * (1 - blend) + self.hips[f] * blend
        return p


def _distance(frame_h: float, fov: float, aspect: float) -> float:
    vfov = math.radians(fov)
    # portrait frames are width-limited for wide shots; widen a bit when aspect < 1
    need_h = frame_h if aspect >= 1 else frame_h * max(1.0, 0.62 / aspect * 0.9)
    return need_h / (2 * math.tan(vfov / 2))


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
        frame_h, blend, elev = SHOTS.get(s.get("shot", "full"), SHOTS["full"])
        shot_fov = int(s.get("fov") or (24 if s.get("shot") == "close" else fov))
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
        for k, f in enumerate(frames):
            u = (f - f0) / max(f1 - f0, 1)
            ue = u * u * (3 - 2 * u)
            yaw = math.radians(base_yaw + sweep * (ue - 0.5))
            dist = dist0 * (d_scale[0] + (d_scale[1] - d_scale[0]) * ue)
            tgt = track.target(f, blend)
            # VMD camera: rotation x is stored negated (positive = camera below looking up)
            rot = (-math.radians(elev), yaw, 0.0)
            interp = camera_interp({k_: EASE_IN_OUT for k_ in "xyzrdv"}) if k == 0 else camera_interp()
            m.cameras.append(CameraKey(frame=int(f), distance=-float(dist), position=tuple(float(x) for x in tgt),
                                       rotation=rot, fov=shot_fov, interp=interp))
        used.append({"start_s": round(s["start"], 3), "end_s": round(s["end"], 3), "shot": s.get("shot"), "move": move,
                     "yaw_deg": round(base_yaw, 1), "elevation_deg": elev})
    # MMD cut = keys on consecutive frames; the importer turns 1-frame gaps into constant steps
    m.cameras.sort(key=lambda k: k.frame)
    dedup: dict[int, CameraKey] = {}
    for k in m.cameras:
        dedup[k.frame] = k
    m.cameras = list(dedup.values())
    return m, used


__all__ = ["make_camera", "plan_shots", "Track", "SHOTS", "LINEAR"]
