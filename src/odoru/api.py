"""High-level pipeline used by both the MCP server and the CLI."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import time
from pathlib import Path
from typing import Callable

import numpy as np

from . import audio, quat
from .camera import Track, make_camera, make_fancam, plan_shots
from .dance import procedural
from .fixups import DEFAULT_FIXUPS, apply_motion_fixups
from .lipsync import VOWELS, make_lipsync, resolve_morphs
from .motion import BoneMotion
from .pmx import PmxModel, read_pmx
from .retarget import retarget
from .rig import OPTIONAL_ROLES, REQUIRED_ROLES, Rig
from .smpl import load_smpl_motion
from .terms import scan_model_terms
from .vmd import CameraKey, Motion, MorphKey, read_vmd, write_vmd

Progress = Callable[[str, float, str], None]
FPS = 30.0
RESOLUTIONS = {"shorts": (1080, 1920), "landscape": (1920, 1080), "square": (1080, 1080)}


def _noop(stage: str, frac: float, msg: str = "") -> None:  # noqa: ARG001
    pass


def _p(path) -> Path:
    p = Path(path).expanduser()
    return p


# ----------------------------------------------------------------------------- model
_MODEL_CACHE: dict[str, tuple[float, PmxModel, Rig]] = {}


def load_model(path: str | Path) -> tuple[PmxModel, Rig]:
    p = _p(path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"model not found: {p}")
    key = str(p)
    mt = p.stat().st_mtime
    hit = _MODEL_CACHE.get(key)
    if hit and hit[0] == mt:
        return hit[1], hit[2]
    m = read_pmx(p)
    rig = Rig.from_pmx(m)
    _MODEL_CACHE[key] = (mt, m, rig)
    return m, rig


def model_height(m: PmxModel) -> float:
    return float(m.positions[:, 1].max() - min(0.0, float(m.positions[:, 1].min()))) if len(m.positions) else 20.0


def inspect_model(path: str | Path) -> dict:
    m, rig = load_model(path)
    names, missing_morphs = resolve_morphs(m.morph_names())
    modes = {0: 0, 1: 0, 2: 0}
    for r in m.rigid_bodies:
        modes[r.mode] = modes.get(r.mode, 0) + 1
    h = model_height(m)
    terms = scan_model_terms(path, m.comment, max_quotes=8)
    return {
        "name": m.name,
        "name_en": m.name_en,
        "comment": m.comment[:600],
        "vertices": int(len(m.positions)),
        "faces": int(len(m.faces)),
        "materials": len(m.materials),
        "bones": len(m.bones),
        "height_units": round(h, 2),
        "height_m_approx": round(h * 0.08, 2),
        "standard_bones_found": {r: rig.names[i] for r, i in rig.roles.items()},
        "required_bones_missing": rig.missing_required(),
        "optional_bones_missing": [r for r in OPTIONAL_ROLES if r not in rig.roles],
        "lipsync_morphs": names,
        "lipsync_morphs_missing": missing_morphs,
        "morph_count": len(m.morphs),
        "morphs": m.morph_names()[:80],
        "rigid_bodies": {"total": len(m.rigid_bodies), "follow_bone": modes.get(0, 0), "physics": modes.get(1, 0),
                         "physics_bone_align": modes.get(2, 0)},
        "joints": len(m.joints),
        "terms": {"mentions": terms["mentions"], "mentions_ai": terms["mentions_ai"],
                  "files": [f["file"] for f in terms["files_scanned"]], "first_quotes": terms["quotes"][:8]},
        "ready_for_dance": not rig.missing_required(),
    }


def check_model_terms(path: str | Path) -> dict:
    m, _ = load_model(path)
    return scan_model_terms(path, m.comment)


# ----------------------------------------------------------------------------- song
def analyze_song(song: str | Path, start: float = 0.0, duration: float | None = None, out_json: str | Path | None = None,
                 use_cache: bool = True) -> dict:
    p = _p(song).resolve()
    if not p.exists():
        raise FileNotFoundError(f"song not found: {p}")
    key = hashlib.sha1(f"{p}|{p.stat().st_mtime}|{p.stat().st_size}|{start}|{duration}|v3".encode()).hexdigest()[:16]
    cache = Path.home() / ".cache" / "odoru" / "analysis" / f"{key}.json"
    if use_cache and cache.exists():
        a = json.loads(cache.read_text(encoding="utf-8"))
    else:
        a = audio.analyze(p, start=start, duration=duration)
        audio.save(a, cache)
    if out_json:
        audio.save(a, out_json)
        a["json"] = str(out_json)
    return a


# ----------------------------------------------------------------------------- dance
def generate_dance(song: str | Path, model: str | Path, out_vmd: str | Path, engine: str = "procedural",
                   style: str = "cute", energy: float = 0.6, seed: int = 0, choreography: list[dict] | None = None,
                   smpl_motion: str | Path | None = None, smpl_fps: float | None = None, smpl_up_axis: str = "y",
                   fixups: dict | None = None, start: float = 0.0, duration: float | None = None,
                   progress: Progress = _noop) -> dict:
    m, rig = load_model(model)
    missing = rig.missing_required()
    if missing:
        raise ValueError(f"model lacks required MMD standard bones: {missing}")
    progress("analyze", 0.05, "analyzing song")
    a = analyze_song(song, start=start, duration=duration)
    t0 = time.time()
    plan = []
    if engine == "procedural":
        progress("dance", 0.3, "procedural choreography")
        local, trans, segs = procedural.generate(a, style=style, energy=energy, seed=seed, choreography=choreography,
                                                 fps=FPS)
        clock = procedural.BeatClock(a["beats"], a["bpm"])
        for s in segs:
            t_a = max(0.0, clock.time_at(s.start)) if s.start > -1e5 else 0.0
            t_b = min(a["duration"], clock.time_at(s.end)) if s.end < 1e5 else a["duration"]
            if t_b > t_a:
                plan.append({"start_s": round(t_a, 2), "end_s": round(t_b, 2), "move": s.move,
                             "intensity": round(s.intensity, 2), "mirror": s.mirror})
    elif engine in ("smpl", "edge", "smpl_file"):
        if not smpl_motion:
            raise ValueError("engine='smpl' needs smpl_motion=<.pkl/.npz> (e.g. EDGE output: smpl_poses + smpl_trans)")
        local, trans, _fps = load_smpl_motion(smpl_motion, fps=smpl_fps, up_axis=smpl_up_axis, target_fps=FPS)
        n_song = int(math.ceil(a["duration"] * FPS)) + 1
        if len(local) < n_song:  # hold the last pose to the end of the song
            pad = n_song - len(local)
            local = np.concatenate([local, np.repeat(local[-1:], pad, 0)])
            trans = np.concatenate([trans, np.repeat(trans[-1:], pad, 0)])
        local, trans = local[:n_song], trans[:n_song]
        plan.append({"source": str(smpl_motion), "frames": int(len(local))})
    else:
        raise ValueError(f"unknown engine '{engine}' (procedural | smpl)")
    progress("retarget", 0.6, "retargeting SMPL -> MMD bones")
    bm = retarget(local, trans, rig, fps=FPS)
    fx = dict(DEFAULT_FIXUPS)
    fx.update(fixups or {})
    rep = apply_motion_fixups(bm, rig, fx)
    progress("write", 0.9, "writing VMD")
    vmd = bm.to_vmd(model_name=m.name)
    write_vmd(vmd, out_vmd)
    return {
        "dance_vmd": str(out_vmd),
        "engine": engine,
        "frames": bm.n,
        "duration_s": round(bm.n / FPS, 2),
        "bone_keys": len(vmd.bones),
        "bones_keyed": sorted({k.name for k in vmd.bones}),
        "bpm": a["bpm"],
        "plan": plan,
        "fixups": rep,
        "seconds": round(time.time() - t0, 1),
    }


# ----------------------------------------------------------------------------- camera
def _dance_track(model: str | Path, dance_vmd: str | Path, n: int) -> tuple[Track, float]:
    from .review import body_points

    m, rig = load_model(model)
    H = model_height(m)
    motion = read_vmd(dance_vmd)
    bm = BoneMotion.from_vmd(motion, n)
    head = rig.idx("head")
    hips = rig.idx("lower") if rig.idx("lower") is not None else rig.idx("center")
    if head is None or hips is None:
        raise ValueError("model needs 頭 and 下半身/センター bones for camera tracking")
    wp, _ = rig.fk(bm.rot, bm.pos, n, only={head, hips})
    return Track(wp[:, head], wp[:, hips], H, FPS, points=body_points(m, rig, bm)), H


def _vocal_activity_from_vmd(lipsync_vmd: str | Path, n: int) -> np.ndarray:
    from .lipsync import MORPH_CANDIDATES

    mo = read_vmd(lipsync_vmd)
    act = np.zeros(n)
    # every vowel morph name make_lipsync may write: あ/ア/a/A ... (a hiragana-only set missed the other three)
    vow = {c for v in VOWELS for c in MORPH_CANDIDATES[v]}
    keys: dict[str, list[MorphKey]] = {}
    for k in mo.morphs:
        if k.name in vow:
            keys.setdefault(k.name, []).append(k)
    for ks in keys.values():
        ks.sort(key=lambda k: k.frame)
        f = np.array([k.frame for k in ks], float)
        w = np.array([k.weight for k in ks], float)
        act = np.maximum(act, np.interp(np.arange(n), f, w))
    return (act > 0.12).astype(float)


def make_camera_vmd(song: str | Path, model: str | Path, dance_vmd: str | Path, out_vmd: str | Path,
                    aspect: str | float = "9:16", style: str = "dynamic", seed: int = 0, fov: int = 30,
                    shots: list[dict] | None = None, lipsync_vmd: str | Path | None = None,
                    start: float = 0.0, duration: float | None = None) -> dict:
    """style 'dynamic' | 'calm' = MV cuts on downbeats; 'fancam' = one uncut 직캠 take (ignored if shots given).
    Every shot reports the % of frames its promised body points are in frame, measured on the written VMD."""
    from .review import framing, sample_camera

    a = analyze_song(song, start=start, duration=duration)
    n = int(math.ceil(a["duration"] * FPS)) + 1
    asp = _aspect(aspect)
    track, H = _dance_track(model, dance_vmd, n)
    vocal = _vocal_activity_from_vmd(lipsync_vmd, n) if lipsync_vmd else None
    if shots:
        plan = [{"start": float(s["start"]), "end": float(s.get("end", 0)), **{k: v for k, v in s.items() if k not in ("start", "end")}}
                for s in sorted(shots, key=lambda s: float(s["start"]))]
        for x, y in zip(plan[:-1], plan[1:]):
            if not x["end"]:
                x["end"] = y["start"]
        if not plan[-1]["end"]:
            plan[-1]["end"] = n / FPS
    elif style == "fancam":
        plan = None
    else:
        plan = plan_shots(a, n, FPS, seed=seed, vocal_activity=vocal, style=style)
    if plan is None:
        beats = np.asarray(a["beats"], float)
        be = np.asarray(a.get("beat_energy") or [0.5] * len(beats), float)[: len(beats)]
        energy = np.interp(np.arange(n) / FPS, beats[: len(be)], be) if len(be) else None
        motion, used = make_fancam(track, n, FPS, aspect=asp, fov=fov, seed=seed, energy=energy)
    else:
        motion, used = make_camera(track, plan, n, FPS, aspect=asp, fov=fov, seed=seed)
    write_vmd(motion, out_vmd)
    cp = sample_camera(read_vmd(out_vmd), n)
    rep = framing(cp, track.points, asp, H, shots=used)
    for u, r in zip(used, rep if len(rep) == len(used) else []):
        u["in_frame_pct"] = r["promised_in_frame_pct"]
        u["all_promised_in_frame_pct"] = r["all_promised_in_frame_pct"]
    return {"camera_vmd": str(out_vmd), "camera_keys": len(motion.cameras), "cuts": len(cp.cuts), "shots": used,
            "model_height_units": round(H, 2)}


def _aspect(aspect: str | float) -> float:
    if isinstance(aspect, (int, float)):
        return float(aspect)
    if ":" in str(aspect):
        w, h = str(aspect).split(":")
        return float(w) / float(h)
    return {"shorts": 9 / 16, "portrait": 9 / 16, "landscape": 16 / 9, "square": 1.0}.get(str(aspect), 9 / 16)


# ----------------------------------------------------------------------------- render
def preroll_motion(motion: Motion, warm: int, kind: str) -> Motion:
    """Shift every key by `warm` frames. Bones: rest pose at frame 0, first pose reached at warm/2 and held;
    morphs: 0 at frame 0; camera: first key copied to frame 0. Gives physics time to settle before song start."""
    out = Motion(model_name=motion.model_name)
    if kind == "bones":
        firsts = {}
        for k in sorted(motion.bones, key=lambda k: k.frame):
            firsts.setdefault(k.name, k)
        for k in motion.bones:
            out.bones.append(type(k)(k.name, k.frame + warm, k.position, k.rotation, k.interp))
        for name, k in firsts.items():
            out.bones.append(type(k)(name, 0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), k.interp))
            if k.frame == 0:
                out.bones.append(type(k)(name, warm // 2, k.position, k.rotation, k.interp))
        out.morphs = [MorphKey(k.name, k.frame + warm, k.weight) for k in motion.morphs]
        names = {k.name for k in motion.morphs}
        out.morphs += [MorphKey(nm, 0, 0.0) for nm in names]
    elif kind == "morphs":
        out.morphs = [MorphKey(k.name, k.frame + warm, k.weight) for k in motion.morphs]
        out.morphs += [MorphKey(nm, 0, 0.0) for nm in {k.name for k in motion.morphs}]
    elif kind == "camera":
        cams = sorted(motion.cameras, key=lambda k: k.frame)
        out.cameras = [CameraKey(k.frame + warm, k.distance, k.position, k.rotation, k.fov, k.perspective, k.interp)
                       for k in cams]
        if cams:
            c = cams[0]
            out.cameras.append(CameraKey(0, c.distance, c.position, c.rotation, c.fov, c.perspective, c.interp))
    return out


def render_video(model: str | Path, song: str | Path, out_mp4: str | Path, dance_vmd: str | Path | None = None,
                 lipsync_vmd: str | Path | None = None, camera_vmd: str | Path | None = None,
                 stage: str | Path | None = None, resolution: str | list[int] = "shorts", scale_percent: int = 100,
                 look: str = "toon", palette: str = "dusk", engine: str = "eevee", quality: str = "standard",
                 fixups: dict | None = None, start: float = 0.0, duration: float | None = None,
                 physics: bool = True, outline: bool = True, bloom: bool = True, keep_frames: bool = False,
                 preview_times: list[float] | None = None, progress: Progress = _noop) -> dict:
    from . import blender

    t0 = time.time()
    m, rig = load_model(model)
    fx = dict(DEFAULT_FIXUPS)
    fx.update(fixups or {})
    a = analyze_song(song, start=start, duration=duration)
    n = int(math.ceil(a["duration"] * FPS))
    warm = 60 if (fx.get("physics_warmup") and physics) else 0
    out_mp4 = _p(out_mp4)
    work = out_mp4.parent / f".{out_mp4.stem}_work"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    prep: dict[str, str | None] = {"dance": None, "lipsync": None, "camera": None}
    report: dict = {}
    if dance_vmd:
        progress("prepare", 0.02, "applying motion fix-ups")
        bm = BoneMotion.from_vmd(read_vmd(dance_vmd), n + 1)
        report["motion_fixups"] = apply_motion_fixups(bm, rig, fx)
        dm = bm.to_vmd(model_name=m.name)
        src_m = read_vmd(dance_vmd)
        dm.morphs = src_m.morphs
        prep["dance"] = str(write_vmd(preroll_motion(dm, warm, "bones") if warm else dm, work / "dance.vmd"))
    if lipsync_vmd:
        lm = read_vmd(lipsync_vmd)
        prep["lipsync"] = str(write_vmd(preroll_motion(lm, warm, "morphs") if warm else lm, work / "lipsync.vmd"))
    if camera_vmd:
        cm = read_vmd(camera_vmd)
        prep["camera"] = str(write_vmd(preroll_motion(cm, warm, "camera") if warm else cm, work / "camera.vmd"))
    if isinstance(resolution, str):
        res = RESOLUTIONS.get(resolution)
        if res is None:
            raise ValueError(f"resolution must be one of {list(RESOLUTIONS)} or [w, h]")
    else:
        res = (int(resolution[0]), int(resolution[1]))
    res = (max(16, int(res[0] * scale_percent / 100) // 2 * 2), max(16, int(res[1] * scale_percent / 100) // 2 * 2))
    beat_frames = [int(round((b - 0.0) * FPS)) + warm for b in a["beats"] if 0 <= b <= a["duration"]]
    frames = None
    if preview_times:
        frames = sorted({min(n - 1, max(0, int(round(t * FPS)))) + warm for t in preview_times})
    cfg = {
        "model": str(_p(model).resolve()),
        "stage": str(_p(stage).resolve()) if stage else None,
        "dance_vmd": prep["dance"], "lipsync_vmd": prep["lipsync"], "camera_vmd": prep["camera"],
        "frames_dir": str(work / "frames"), "frame_start": warm, "frame_end": warm + n - 1, "frames": frames,
        "resolution": list(res), "fps": FPS, "look": look, "palette": palette, "engine": engine,
        "samples": {"draft": 8, "standard": 16, "high": 48}.get(quality, 16),
        "fixups": fx, "physics": physics, "outline": outline, "bloom": bloom, "beat_frames": beat_frames,
    }
    total = len(frames) if frames else n

    def on_prog(i, tot):
        progress("render", 0.05 + 0.85 * i / max(tot, 1), f"frame {i}/{tot}")

    progress("render", 0.05, f"Blender: {total} frames at {res[0]}x{res[1]}")
    rep = blender.run_job(cfg, on_progress=on_prog)
    report["blender"] = rep
    fdir = work / "frames"
    if frames:
        outs = []
        for f in frames:
            src = fdir / f"{f:06d}.png"
            dst = out_mp4.parent / f"{out_mp4.stem}_t{(f - warm) / FPS:06.2f}.png"
            shutil.copy(src, dst)
            outs.append(str(dst))
        if not keep_frames:
            shutil.rmtree(work, ignore_errors=True)
        return {"previews": outs, "resolution": list(res), "report": report, "seconds": round(time.time() - t0, 1)}
    progress("encode", 0.92, "ffmpeg encode + mux audio")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [audio.ffmpeg_bin(), "-y", "-v", "error", "-framerate", str(int(FPS)), "-start_number", str(warm),
           "-i", str(fdir / "%06d.png"), "-ss", f"{start:.3f}", "-t", f"{n / FPS:.3f}", "-i", str(_p(song)),
           "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", "-preset", "medium",
           "-threads", "4", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(out_mp4)]
    subprocess.run(cmd, check=True, capture_output=True)
    if not keep_frames:
        shutil.rmtree(work, ignore_errors=True)
    return {"video": str(out_mp4), "frames": n, "fps": FPS, "resolution": list(res), "duration_s": round(n / FPS, 2),
            "report": report, "seconds": round(time.time() - t0, 1)}


# ----------------------------------------------------------------------------- one shot
def run_pipeline(song: str | Path, model: str | Path, out_dir: str | Path, style: str = "cute", energy: float = 0.6,
                 seed: int = 0, engine: str = "procedural", smpl_motion: str | None = None,
                 choreography: list[dict] | None = None, shots: list[dict] | None = None,
                 expressions: list[dict] | None = None, vocal_separation: str = "auto", camera_style: str = "dynamic",
                 resolution: str | list[int] = "shorts", scale_percent: int = 100, look: str = "toon",
                 palette: str = "dusk", render_engine: str = "eevee", quality: str = "standard",
                 fixups: dict | None = None, start: float = 0.0, duration: float | None = None,
                 stage: str | None = None, render: bool = True, vocals_path: str | None = None,
                 progress: Progress = _noop) -> dict:
    out = _p(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    m, rig = load_model(model)
    terms = scan_model_terms(model, m.comment, max_quotes=6)
    progress("analyze", 0.02, "song analysis")
    a = analyze_song(song, start=start, duration=duration, out_json=out / "analysis.json")
    res_name = resolution if isinstance(resolution, str) else "custom"
    aspect = (resolution[0] / resolution[1]) if not isinstance(resolution, str) else _aspect(
        {"shorts": "9:16", "landscape": "16:9", "square": "1:1"}.get(resolution, "9:16"))
    progress("lipsync", 0.06, "vocal separation + vowel tracking")
    lip = make_lipsync(song, out / "lipsync.vmd", model_morphs=m.morph_names(), method=vocal_separation, start=start,
                       duration=duration, expressions=expressions, sections=a["sections"], model_name=m.name,
                       vocals_path=vocals_path)
    progress("dance", 0.15, "dance generation")
    dance = generate_dance(song, model, out / "dance.vmd", engine=engine, style=style, energy=energy, seed=seed,
                           choreography=choreography, smpl_motion=smpl_motion, fixups=fixups, start=start,
                           duration=duration)
    progress("camera", 0.2, "camera work")
    cam = make_camera_vmd(song, model, out / "dance.vmd", out / "camera.vmd", aspect=aspect, style=camera_style,
                          seed=seed, shots=shots, lipsync_vmd=out / "lipsync.vmd", start=start, duration=duration)
    result = {"out_dir": str(out), "analysis_json": str(out / "analysis.json"), "bpm": a["bpm"], "drops_s": a["drops"],
              "dance": dance, "lipsync": lip, "camera": cam,
              "model_terms": {"mentions": terms["mentions"], "mentions_ai": terms["mentions_ai"],
                              "first_quotes": terms["quotes"][:6]}}
    if render:
        def sub(stage_name, frac, msg):
            progress(stage_name, 0.22 + 0.78 * frac, msg)

        vid = render_video(model, song, out / "video.mp4", dance_vmd=out / "dance.vmd", lipsync_vmd=out / "lipsync.vmd",
                           camera_vmd=out / "camera.vmd", stage=stage, resolution=resolution, scale_percent=scale_percent,
                           look=look, palette=palette, engine=render_engine, quality=quality, fixups=fixups,
                           start=start, duration=duration, progress=sub)
        result["video"] = vid
    result["resolution_preset"] = res_name
    return result


__all__ = ["inspect_model", "check_model_terms", "analyze_song", "generate_dance", "make_camera_vmd", "render_video",
           "run_pipeline", "VOWELS", "REQUIRED_ROLES", "quat"]
