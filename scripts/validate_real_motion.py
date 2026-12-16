"""Measurements behind docs/features/real-motion-passthrough.md. No Blender: render_video's Blender call is stubbed
out, so only its prepare step (the VMDs Blender would import) runs.

    # what render_video hands to Blender for a user VMD, for any odoru source tree (e.g. a checkout of main)
    uv run python scripts/validate_real_motion.py fixture OUT_DIR [--src PATH/TO/src]
    uv run python scripts/validate_real_motion.py prep OUT_DIR --model M.pmx --song S.wav --dance D.vmd
                 [--camera C.vmd] [--lipsync L.vmd] [--start 3 --duration 12.5] [--src PATH/TO/src]
    # the rule bugs fixed here, reproduced on any source tree (main: all reproduce; this branch: none)
    uv run python scripts/validate_real_motion.py regressions OUT_DIR [--src PATH/TO/src]
    # 足ＩＫ planted-foot drift and floor penetration of a VMD on a model
    uv run python scripts/validate_real_motion.py feet D.vmd --model M.pmx [--frames N] [--offset 60]
    # engine='smpl' on AIST++ motion files (download motions.zip yourself; nothing from it belongs in the repo)
    uv run python scripts/validate_real_motion.py aist OUT_DIR --motions AIST/motions --ignore ignore_list.txt
                 --seqs gBR_sBM_cAll_d04_mBR0_ch02,...

Foot metric (the same FK metric as the framing review, which reproduces the README's 0.007 units/frame on the
hero dance): 足ＩＫ world position by forward kinematics; a foot is planted while 足ＩＫ is within 5 % of the
leg length of its rest height; drift = mean horizontal 足ＩＫ displacement per frame over consecutive planted
frames; penetration = deepest 足ＩＫ position below its rest height. MMD units (1 unit ~ 8 cm).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np

from odoru import quat
from odoru.motion import BoneMotion
from odoru.pmx import read_pmx
from odoru.rig import Rig
from odoru.vmd import (BoneKey, CameraKey, IKKey, LightKey, Motion, MorphKey, ShadowKey, bone_interp, camera_interp,
                       read_vmd, sample_bone_tracks, write_vmd)

LINEAR_BLOCK = bone_interp()

RUNNER = r"""
import json, sys
from odoru import api, blender
class Stop(Exception):
    pass
def stub(cfg, **_):
    raise Stop(cfg)
blender.run_job = stub
a = json.loads(sys.argv[1])
try:
    api.render_video(a["model"], a["song"], a["out_mp4"], dance_vmd=a.get("dance"), lipsync_vmd=a.get("lipsync"),
                     camera_vmd=a.get("camera"), fixups=a.get("fixups"), start=a.get("start", 0.0),
                     duration=a.get("duration"))
except Stop as e:
    print("ODORU_CFG " + json.dumps({"cfg": e.args[0], "odoru": api.__file__}, default=str))
"""

# The rule bugs of this branch, reproduced on any odoru tree (no IK/light API needed, so it also runs on main).
REGRESSIONS = r"""
import json, os, pickle, sys, wave
from pathlib import Path
import numpy as np
from odoru import api, blender, quat, smpl
from odoru.demo_assets import make_mannequin
from odoru.fixups import clamp_limbs
from odoru.motion import BoneMotion
from odoru.pmx import read_pmx
from odoru.rig import Rig
from odoru.vmd import BoneKey, Motion, sample_bone_tracks

W = Path(sys.argv[1])
out = {"odoru": api.__file__}
# 1. pre-roll: a bone first keyed at frame 30 must hold that pose from song frame 0
m = Motion()
pose = tuple(quat.from_axis_angle(np.array([0, 0, 1.0]), 0.8))
m.bones += [BoneKey("右腕", 30, (0, 0, 0), pose), BoneKey("右腕", 60, (0, 0, 0), (0, 0, 0, 1.0))]
_, R = sample_bone_tracks(api.preroll_motion(m, 60, "bones"), 121)["右腕"]
dev = quat.angle_of(quat.mul(quat.conj(R[60:91]), np.asarray(pose)))
out["preroll_late_bone_max_dev_deg_song_frames_0_30"] = round(float(np.degrees(dev.max())), 3)
# 2. clamp_limbs: left foot crossed onto the right foot's line, planted for 10 frames, then in the air
p = make_mannequin(W / "m" / "m.pmx")
rig = Rig.from_pmx(read_pmx(p))
ikL, ikR = rig.idx("legik_L"), rig.idx("legik_R")
left = np.zeros((20, 3))
left[:, 0] = -(rig.rest[ikL][0] - rig.rest[ikR][0])
left[10:, 1] = 0.2 * rig.leg_length()
bm = BoneMotion(n=20)
bm.pos[rig.names[ikL]], bm.pos[rig.names[ikR]] = left.copy(), np.zeros((20, 3))
clamp_limbs(bm, rig)
out["clamp_planted_foot_slid_units"] = round(float(np.abs(bm.pos[rig.names[ikL]][:10] - left[:10]).max()), 4)
out["clamp_other_planted_foot_slid_units"] = round(float(np.abs(bm.pos[rig.names[ikR]][:10]).max()), 4)
# 3. a pickle whose __reduce__ runs a shell command (touch a marker file)
class X:
    def __reduce__(self):
        return os.system, (f"touch {W / 'marker'}",)
with open(W / "evil.pkl", "wb") as f:
    pickle.dump({"smpl_poses": np.zeros((4, 72)), "x": X()}, f)
try:
    smpl.load_smpl_motion(W / "evil.pkl")
    out["pickle_exploit"] = "loaded"
except Exception as e:
    out["pickle_exploit"] = f"{type(e).__name__}: {str(e)[:80]}"
out["pickle_marker_file_created"] = (W / "marker").exists()
# 4. run_pipeline: count motion fix-up passes up to the Blender call (stubbed); 5. ODORU_HOME caches
sr = 22050
y = np.zeros(sr * 4)
for t in np.arange(0.25, 4, 0.5):
    i = int(t * sr)
    y[i:i + 800] += np.sin(2 * np.pi * 70 * np.arange(800) / sr) * np.exp(-np.arange(800) / 200)
with wave.open(str(W / "song.wav"), "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(sr)
    w.writeframes((y / np.abs(y).max() * 20000).astype("<i2").tobytes())
calls = []
real = api.apply_motion_fixups
api.apply_motion_fixups = lambda *a, **k: calls.append(1) or real(*a, **k)
class Stop(Exception):
    pass
def stub(cfg, **_):
    raise Stop(cfg)
blender.run_job = stub
os.environ["ODORU_HOME"] = str(W / "oh")
try:
    api.run_pipeline(W / "song.wav", p, W / "out", vocal_separation="none")
except Stop:
    pass
out["run_pipeline_motion_fixup_calls"] = len(calls)
out["analysis_cache_under_ODORU_HOME"] = (W / "oh" / "analysis").exists()
print(json.dumps(out, indent=1))
"""


# ----------------------------------------------------------------------------- feet
def load_rig(model: str | Path) -> Rig:
    return Rig.from_pmx(read_pmx(model))


def sample(motion: Motion, n: int, offset: int = 0) -> BoneMotion:
    """BoneMotion of frames offset .. offset+n-1 (Bezier-aware sampling)."""
    bm = BoneMotion.from_vmd(motion, n + offset)
    out = BoneMotion(n=n)
    out.rot = {k: v[offset:] for k, v in bm.rot.items()}
    out.pos = {k: v[offset:] for k, v in bm.pos.items()}
    return out


def foot_metrics(rig: Rig, bm: BoneMotion) -> dict:
    L = rig.leg_length()
    ids = {s: rig.idx(f"legik_{s}") for s in "LR"}
    wp, _ = rig.fk(bm.rot, bm.pos, bm.n, only={i for i in ids.values() if i is not None})
    rep: dict = {}
    for s, ik in ids.items():
        if ik is None:
            continue
        A = wp[:, ik]
        h = A[:, 1] - rig.rest[ik][1]
        planted = h < 0.05 * L
        v = np.zeros(len(A))
        v[1:] = np.linalg.norm(np.diff(A[:, [0, 2]], axis=0), axis=1)
        both = planted & np.r_[False, planted[:-1]]
        rep[s] = {"planted_pct": round(100 * float(planted.mean()), 1),
                  "drift_per_frame": round(float(v[both].mean()), 4) if both.any() else 0.0,
                  "drift_p95": round(float(np.percentile(v[both], 95)), 4) if both.any() else 0.0,
                  "penetration": round(max(0.0, float(-h.min())), 4)}
    sides = [rep[s] for s in "LR" if s in rep]
    rep["drift_per_frame"] = round(float(np.mean([x["drift_per_frame"] for x in sides])), 4)
    rep["penetration"] = round(max(x["penetration"] for x in sides), 4)
    return rep


def motion_deviation(a: Motion, b: Motion, n: int, b_offset: int) -> dict:
    """Max difference between two VMDs' sampled bone tracks (b shifted by b_offset frames)."""
    sa, sb = sample_bone_tracks(a, n), sample_bone_tracks(b, n + b_offset)
    rot, pos = 0.0, 0.0
    for name, (P, R) in sa.items():
        if name not in sb:
            continue
        P2, R2 = sb[name][0][b_offset:], sb[name][1][b_offset:]
        rot = max(rot, float(np.degrees(quat.angle_of(quat.mul(quat.conj(R), R2)).max())))
        pos = max(pos, float(np.abs(P - P2).max()))
    return {"max_rot_deg": round(rot, 4), "max_pos_units": round(pos, 4)}


# ----------------------------------------------------------------------------- prep
def run_prepare(args: dict, src: str | None) -> dict:
    env = dict(os.environ)
    env.pop("ODORU_BLENDER_WRAPPER", None)
    if src:
        env["PYTHONPATH"] = str(Path(src).resolve())
    r = subprocess.run([sys.executable, "-c", RUNNER, json.dumps(args)], capture_output=True, text=True, env=env,
                       cwd=args["work_dir"])
    for line in r.stdout.splitlines():
        if line.startswith("ODORU_CFG "):
            return json.loads(line[len("ODORU_CFG "):])
    raise RuntimeError(r.stdout[-2000:] + r.stderr[-4000:])


def compare_prep(rig: Rig, cfg: dict, dance: str | None, camera: str | None, n: int) -> dict:
    warm = int(cfg["frame_start"])
    rep: dict = {"warm_frames": warm, "motion_fixups_sent_to_blender": {k: cfg["fixups"].get(k) for k in
                                                                        ("foot_grounding", "clamp_limbs")}}
    if dance:
        src, out = read_vmd(dance), read_vmd(cfg["dance_vmd"])
        song = [k for k in out.bones if k.frame >= warm]
        have = {(k.name, k.frame - warm, k.position, k.rotation, k.interp) for k in song}
        by_pos = {(k.name, k.frame - warm): k for k in song}
        work_iks = {(w.frame, w.show, tuple(w.ik)) for w in out.iks}
        rep["dance"] = {
            "src_bone_keys": len(src.bones), "work_bone_keys_in_song": len(song),
            "src_keys_kept_exactly": sum((k.name, k.frame, k.position, k.rotation, k.interp) in have
                                         for k in src.bones),
            "src_interp_blocks_kept": sum(by_pos.get((k.name, k.frame)) is not None
                                          and by_pos[(k.name, k.frame)].interp == k.interp for k in src.bones),
            "src_nonlinear_interp_keys": sum(k.interp != LINEAR_BLOCK for k in src.bones),
            "work_nonlinear_interp_keys": sum(k.interp != LINEAR_BLOCK for k in song),
            "src_ik_show_keys": len(src.iks),
            "work_ik_show_keys_shifted": sum((k.frame + warm, k.show, tuple(k.ik)) in work_iks for k in src.iks),
            "src_morph_keys": len(src.morphs),
            "work_morph_keys_shifted": sum((k.name, k.frame + warm, k.weight) in {(w.name, w.frame, w.weight) for w in
                                                                                 out.morphs} for k in src.morphs),
            "sampled_motion_change": motion_deviation(src, out, n, warm),
            "feet_src": foot_metrics(rig, sample(src, n)),
            "feet_work": foot_metrics(rig, sample(out, n, warm)),
        }
    if camera:
        src, out = read_vmd(camera), read_vmd(cfg["camera_vmd"])
        song = {k.frame - warm: k for k in out.cameras if k.frame >= warm}
        rep["camera"] = {
            "src_camera_keys": len(src.cameras),
            "camera_interp_blocks_kept": sum(song.get(k.frame) is not None and song[k.frame].interp == k.interp
                                             for k in src.cameras),
            "src_light_keys": len(src.lights), "work_light_keys_shifted": sum(
                (k.frame + warm, k.color, k.direction) in {(w.frame, w.color, w.direction) for w in out.lights}
                for k in src.lights),
            "src_shadow_keys": len(src.shadows), "work_shadow_keys_shifted": sum(
                (k.frame + warm, k.mode) in {(w.frame, w.mode) for w in out.shadows} for k in src.shadows),
        }
    return rep


def prep(out: Path, model: str, song: str, dance: str | None, camera: str | None = None, lipsync: str | None = None,
         src: str | None = None, start: float = 0.0, duration: float | None = None, fixups: dict | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = run_prepare({"model": str(model), "song": str(song), "out_mp4": str(out / "video.mp4"), "dance": dance,
                       "camera": camera, "lipsync": lipsync, "start": start, "duration": duration, "fixups": fixups,
                       "work_dir": str(out)}, src)
    cfg = res["cfg"]
    n = int(cfg["frame_end"]) - int(cfg["frame_start"]) + 1
    rep = {"odoru_source": res["odoru"], "song_frames": n, "prepare_seconds": round(time.time() - t0, 2)}
    rep.update(compare_prep(load_rig(model), cfg, dance, camera, n))
    rep["work_files"] = {k: cfg[k] for k in ("dance_vmd", "lipsync_vmd", "camera_vmd")}
    return rep


# ----------------------------------------------------------------------------- fixture
def click_song(path: Path, seconds: float, bpm: float = 120.0, sr: int = 22050) -> Path:
    y = np.zeros(int(sr * seconds))
    for t in np.arange(0.25, seconds, 60 / bpm):
        i = int(t * sr)
        k = np.arange(min(800, len(y) - i))
        y[i:i + len(k)] += np.sin(2 * np.pi * 70 * k / sr) * np.exp(-k / 200)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((y / max(np.abs(y).max(), 1e-9) * 20000).astype("<i2").tobytes())
    return path


def build_fixture(d: Path) -> tuple[Path, Path]:
    """Hand-built 'human-authored' VMDs: a 4 s dance on 8 bones with non-linear Bezier handles, leg IK off for the
    first second, a hide/show key and blink morphs; a camera VMD with Bezier camera handles, light and self-shadow
    keys."""
    rng = np.random.default_rng(7)
    dance = Motion("user model")
    bones = ["センター", "上半身", "首", "頭", "左腕", "右腕", "左ひじ", "右ひじ"]
    for b in bones:
        for f in range(0 if b != "右ひじ" else 17, 120, 9):
            axis = rng.normal(size=3)
            q = tuple(quat.from_axis_angle(axis / np.linalg.norm(axis), float(rng.uniform(-0.6, 0.6))))
            p = tuple(rng.uniform(-1, 1, 3)) if b == "センター" else (0.0, 0.0, 0.0)
            h = {c: tuple(int(v) for v in rng.integers(0, 128, 4)) for c in "xyzr"}
            dance.bones.append(BoneKey(b, f, p, q, bone_interp(h)))
    dance.iks += [IKKey(0, True, [("左足ＩＫ", False), ("右足ＩＫ", False)]),
                  IKKey(30, True, [("左足ＩＫ", True), ("右足ＩＫ", True)]), IKKey(90, False, []), IKKey(96, True, [])]
    dance.morphs += [MorphKey("まばたき", f, w) for f, w in ((10, 0.0), (13, 1.0), (16, 0.0), (70, 0.0), (73, 1.0))]
    cam = Motion("カメラ・照明")
    for i, f in enumerate(range(0, 120, 20)):
        h = {c: tuple(int(v) for v in rng.integers(0, 128, 4)) for c in ("x", "y", "z", "r", "d", "v")}
        cam.cameras.append(CameraKey(f, -30.0 - i, (0.0, 10.0 + 0.5 * i, 0.0), (0.05 * i, 0.3 * i, 0.0), 30 + i,
                                     interp=camera_interp(h)))
    cam.lights += [LightKey(0, (0.602, 0.602, 0.602), (-0.5, -1.0, 0.5)),
                   LightKey(48, (0.9, 0.5, 0.4), (0.3, -1.0, 0.2))]
    cam.shadows += [ShadowKey(0, 1, 0.0045), ShadowKey(60, 2, 0.012)]
    return write_vmd(dance, d / "fixture_dance.vmd"), write_vmd(cam, d / "fixture_camera.vmd")


def fixture(out: Path, src: str | None) -> dict:
    from odoru.demo_assets import make_mannequin

    out.mkdir(parents=True, exist_ok=True)
    model = make_mannequin(out / "mannequin" / "mannequin.pmx")
    song = click_song(out / "click4s.wav", 4.0)
    dance, cam = build_fixture(out)
    return prep(out / "prep", str(model), str(song), str(dance), str(cam), src=src)


# ----------------------------------------------------------------------------- AIST++
def smpl_ankle_metrics(q: np.ndarray, t: np.ndarray, leg_units: float) -> dict:
    """Control for the retarget: the same planted/drift metric on the SMPL ankle joints of the source motion
    (generic SMPL-layout skeleton, floor = 5th percentile ankle height as in retarget.py), scaled to MMD units by
    the leg-length ratio retarget.py uses for the root."""
    from odoru import smpl

    wp, _ = smpl.fk(q, t)
    k = leg_units / smpl.LEG
    ank = wp[:, [smpl.J["l_ankle"], smpl.J["r_ankle"]]]
    floor = float(np.percentile(ank[..., 1].min(axis=1), 5))
    out = {}
    for i, s in enumerate("LR"):
        A = ank[:, i]
        planted = A[:, 1] - floor < 0.05 * smpl.LEG
        v = np.zeros(len(A))
        v[1:] = np.linalg.norm(np.diff(A[:, [0, 2]], axis=0), axis=1) * k
        both = planted & np.r_[False, planted[:-1]]
        out[s] = {"planted_pct": round(100 * float(planted.mean()), 1),
                  "drift_per_frame": round(float(v[both].mean()), 4) if both.any() else 0.0}
    out["drift_per_frame"] = round((out["L"]["drift_per_frame"] + out["R"]["drift_per_frame"]) / 2, 4)
    return out


def aist(out: Path, motions: Path, ignore: Path | None, seqs: list[str]) -> dict:
    from odoru import api, smpl
    from odoru.demo_assets import make_mannequin

    out.mkdir(parents=True, exist_ok=True)
    skip = set(ignore.read_text().split()) if ignore else set()
    bad = [s for s in seqs if s in skip]
    if bad:
        raise SystemExit(f"in ignore_list.txt: {bad}")
    model = make_mannequin(out / "mannequin" / "mannequin.pmx")
    rig = load_rig(model)
    lens = {s: len(smpl.safe_load_pickle(motions / f"{s}.pkl")["smpl_poses"]) for s in seqs}
    song = click_song(out / "click.wav", max(lens.values()) / 60 + 3.0, bpm=120)
    rep: dict = {"model": "CC0 odoru demo mannequin", "song": "click track (duration only)", "sequences": {}}
    for s in seqs:
        pkl = motions / f"{s}.pkl"
        N = lens[s]
        q, t, _ = smpl.load_smpl_motion(pkl, fps=60)
        r: dict = {"source_frames_60fps": N, "source_s": round(N / 60, 2),
                   "nan_in_loaded_motion": bool(np.isnan(q).any() or np.isnan(t).any()),
                   "smpl_source_feet": smpl_ankle_metrics(q, t, rig.leg_length())}
        for tag, fx in (("raw", {"foot_grounding": False, "clamp_limbs": False}),
                        ("grounding_only", {"foot_grounding": True, "clamp_limbs": False}),
                        ("clamp_only", {"foot_grounding": False, "clamp_limbs": True}), ("fixed", None)):
            t0 = time.time()
            g = api.generate_dance(song, model, out / s / f"{tag}.vmd", engine="smpl", smpl_motion=str(pkl),
                                   smpl_fps=60, fixups=fx, duration=N / 60)
            sec = round(time.time() - t0, 2)
            mo = read_vmd(out / s / f"{tag}.vmd")
            vals = np.array([v for k in mo.bones for v in (*k.position, *k.rotation)])
            r[tag] = {"seconds": sec, "frames": g["frames"], "motion_frames": g["plan"][0]["motion_frames"],
                      "bone_keys": g["bone_keys"], "nan_in_vmd": bool(not np.isfinite(vals).all()),
                      "feet": foot_metrics(rig, sample(mo, g["frames"]))}
            if tag != "raw":
                r[tag]["fixups_report"] = g["fixups"]
        rep["sequences"][s] = r
    # run_pipeline: smpl_fps must reach generate_dance (AIST++ files carry no fps key)
    s0 = seqs[0]
    N = lens[s0]
    pipe = {}
    for fps in (60, None):
        t0 = time.time()
        r = api.run_pipeline(song, model, out / f"pipeline_fps{fps}", engine="smpl",
                             smpl_motion=str(motions / f"{s0}.pkl"), smpl_fps=fps, vocal_separation="none",
                             render=False, duration=N / 60 + 2.0)
        pl = r["dance"]["plan"][0]
        pipe[f"smpl_fps={fps}"] = {"motion_frames": pl["motion_frames"], "expected_n_over_2": N / 2,
                                   "held_frames": pl["held_frames"], "cut_frames": pl["cut_frames"],
                                   "seconds": round(time.time() - t0, 2)}
    rep["run_pipeline"] = {"sequence": s0, **pipe}
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fixture")
    f.add_argument("out")
    f.add_argument("--src")
    p = sub.add_parser("prep")
    p.add_argument("out")
    for k in ("--model", "--song", "--dance"):
        p.add_argument(k, required=True)
    for k in ("--camera", "--lipsync", "--src"):
        p.add_argument(k)
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--duration", type=float)
    p.add_argument("--fixups", type=json.loads)
    ft = sub.add_parser("feet")
    ft.add_argument("vmd")
    ft.add_argument("--model", required=True)
    ft.add_argument("--frames", type=int)
    ft.add_argument("--offset", type=int, default=0)
    rg = sub.add_parser("regressions")
    rg.add_argument("out")
    rg.add_argument("--src")
    a = sub.add_parser("aist")
    a.add_argument("out")
    a.add_argument("--motions", required=True)
    a.add_argument("--ignore")
    a.add_argument("--seqs", required=True)
    args = ap.parse_args()
    t0 = time.time()
    if args.cmd == "fixture":
        rep = fixture(Path(args.out), args.src)
    elif args.cmd == "prep":
        rep = prep(Path(args.out), args.model, args.song, args.dance, args.camera, args.lipsync, args.src, args.start,
                   args.duration, args.fixups)
    elif args.cmd == "regressions":
        env = dict(os.environ)
        env.pop("ODORU_BLENDER_WRAPPER", None)
        if args.src:
            env["PYTHONPATH"] = str(Path(args.src).resolve())
        Path(args.out).mkdir(parents=True, exist_ok=True)
        r = subprocess.run([sys.executable, "-c", REGRESSIONS, str(Path(args.out).resolve())], capture_output=True,
                           text=True, env=env, cwd=args.out)
        if r.returncode:
            raise SystemExit(r.stderr[-3000:])
        rep = json.loads(r.stdout[r.stdout.index("{"):])
    elif args.cmd == "feet":
        mo = read_vmd(args.vmd)
        n = args.frames or (mo.last_frame + 1 - args.offset)
        rep = foot_metrics(load_rig(args.model), sample(mo, n, args.offset))
    else:
        rep = aist(Path(args.out), Path(args.motions), Path(args.ignore) if args.ignore else None,
                   [s.strip() for s in args.seqs.split(",") if s.strip()])
    rep["wall_s"] = round(time.time() - t0, 2)
    print(json.dumps(rep, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
