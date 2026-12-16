"""Framing bench: are the body points each shot promises actually in frame? Paired before/after on the CC0 demo.

    uv run python scripts/bench_framing.py [--quick]

For every configuration (song segment x dance style x seed x aspect) the SAME shot plan is rendered twice:
"before" = the original framing (Track without body points: the pre-solver code path, which writes the same bytes
as main's make_camera for the same plan) and "after" = the per-shot framing solver. Both cameras are
written as VMD, read back, sampled per frame exactly as MMD Tools interpolates them and projected with
review.py. Also measured: the 직캠 fancam (cuts, whole-body in-frame %, angular speed, determinism) and a
re-implementation of vmd-camera-generator's 正面固定モード (front-fixed baseline, see below).
"""

from __future__ import annotations

import argparse
import hashlib
import math
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from odoru import api
from odoru.camera import FANCAM_MAX_DEG_PER_S, Track, camera_basis, make_camera, make_fancam, plan_shots
from odoru.demo_assets import make_mannequin, make_song
from odoru.lipsync import make_lipsync
from odoru.review import framing, sample_camera
from odoru.vmd import CameraKey, Motion, read_vmd, sample_bone_tracks, write_vmd

FPS = 30.0
FULL = ("wide", "full", "low_hero", "high")


def front_fixed(dance_vmd: Path, rig, n: int) -> Motion:
    """vmd-camera-generator 正面固定モード (src/lib/camera.ts generateFixedFrontMotion, MIT, 2026-11):
    look-at x/z = sum of the センター + 全ての親 + グルーブ key positions, y = max(eyeHeight * 0.7, 8), rotation 0,
    distance 45 (written -45), fov 30, a key every 15 frames with its S-curve interpolation bytes. eyeHeight is its
    model.ts rule: 両目/目/左目/右目 bone height, else 頭 + 0.8, else 首 + 1.8."""
    tracks = sample_bone_tracks(read_vmd(dance_vmd), n)
    xz = np.zeros((n, 2))
    for b in ("センター", "全ての親", "グルーブ"):
        if b in tracks:
            xz += tracks[b][0][:, [0, 2]]
    names = {nm: i for i, nm in enumerate(rig.names)}
    eye = next((rig.rest[names[b]][1] for b in ("両目", "目", "左目", "右目") if b in names), None)
    if eye is None:
        eye = rig.rest[names["頭"]][1] + 0.8 if "頭" in names else rig.rest[names["首"]][1] + 1.8
    ty = max(eye * 0.7, 8.0)
    interp = bytes([32, 95, 0, 127] * 3 + [45, 82, 10, 117] + [25, 102, 0, 127] + [32, 95, 0, 127])
    frames = list(range(0, n, 15)) + ([n - 1] if (n - 1) % 15 else [])
    m = Motion(model_name="カメラ・照明")
    for f in frames:
        m.cameras.append(CameraKey(f, -45.0, (float(xz[f, 0]), ty, float(xz[f, 1])), (0.0, 0.0, 0.0), 30, True, interp))
    return m


def angular_speed_deg_s(vmd: Path, n: int) -> np.ndarray:
    cp = sample_camera(read_vmd(vmd), n)
    _, r, u, f = camera_basis(cp.target, cp.distance, cp.rot)
    R = np.stack([r, u, f], -1)
    rel = np.einsum("nji,njk->nik", R[:-1], R[1:])
    cos = np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1)
    return np.degrees(np.arccos(cos)) * FPS


def run(quick: bool = False) -> None:
    t_all = time.time()
    work = Path(tempfile.mkdtemp(prefix="odoru_bench_framing_"))
    try:
        model = make_mannequin(work / "m" / "mannequin.pmx")
        song = make_song(work / "song.wav", work / "vocals.wav")
        m, rig = api.load_model(model)
        H = api.model_height(m)
        segments = {"hero 3.0+12.5 s": (3.0, 12.5)} if quick else {"hero 3.0+12.5 s": (3.0, 12.5), "full 15.5 s": (0.0, None)}
        styles = ("cute",) if quick else ("cute", "cool", "energetic")
        seeds = (0,) if quick else (0, 1, 2)
        aspects = {"9:16": 9 / 16, "16:9": 16 / 9, "1:1": 1.0}
        rows, fan, ff = [], [], []
        for seg, (st, du) in segments.items():
            a = api.analyze_song(song, start=st, duration=du)
            n = int(math.ceil(a["duration"] * FPS)) + 1
            lip = work / f"lip_{st}.vmd"
            make_lipsync(song, lip, model_morphs=m.morph_names(), start=st, duration=du, sections=a["sections"],
                         vocals_path=str(work / "vocals.wav"))
            vocal = api._vocal_activity_from_vmd(lip, n)
            for style in styles:
                for seed in seeds:
                    dance = work / f"dance_{st}_{style}_{seed}.vmd"
                    api.generate_dance(song, model, dance, style=style, seed=seed, start=st, duration=du)
                    tr, _ = api._dance_track(model, dance, n)
                    old = Track(np.zeros((n, 3)), np.zeros((n, 3)), H)
                    old.head, old.hips = tr.head, tr.hips
                    plan = plan_shots(a, n, FPS, seed=seed, vocal_activity=vocal, style="dynamic")
                    for an, asp in aspects.items():
                        for label, track in (("before", old), ("after", tr)):
                            mo, used = make_camera(track, plan, n, FPS, aspect=asp, seed=seed)
                            p = write_vmd(mo, work / f"cam_{label}.vmd")
                            rep = framing(sample_camera(read_vmd(p), n), tr.points, asp, H, shots=used)
                            cp = sample_camera(read_vmd(p), n)
                            eye, *_ = camera_basis(cp.target, cp.distance, cp.rot)
                            clear = eye[:, 1] - min(0.0, float(min(tr.points[k][:, 1].min() for k in ("toe_L", "toe_R"))))
                            for r in rep:
                                a_, b_ = int(round(r["start_s"] * FPS)), int(round(r["end_s"] * FPS))
                                rows.append({"seg": seg, "style": style, "seed": seed, "aspect": an, "label": label,
                                             "kind": r["kind"], "frames": r["frames"], "all": r["all_promised_in_frame_pct"],
                                             "pts": r["promised_in_frame_pct"], "size": r["frame_height_in_body_heights"],
                                             "raised": r["promise"].get("raised_hand_frames", 0),
                                             "eye_ok": int((clear[a_:b_] >= 0.1 * H).sum()), "eye_min_H": float(clear[a_:b_].min() / H),
                                             "start": r["start_s"], "end": r["end_s"]})
                        # fancam
                        be = np.asarray(a["beat_energy"], float)
                        energy = np.interp(np.arange(n) / FPS, np.asarray(a["beats"])[: len(be)], be)
                        t0 = time.time()
                        mo, used = make_fancam(tr, n, FPS, aspect=asp, seed=seed, energy=energy)
                        dt = time.time() - t0
                        p1 = write_vmd(mo, work / "fan1.vmd")
                        mo2, _ = make_fancam(tr, n, FPS, aspect=asp, seed=seed, energy=energy)
                        p2 = write_vmd(mo2, work / "fan2.vmd")
                        same = hashlib.sha256(p1.read_bytes()).digest() == hashlib.sha256(p2.read_bytes()).digest()
                        cp = sample_camera(read_vmd(p1), n)
                        rep = framing(cp, tr.points, asp, H, shots=used)[0]
                        w = angular_speed_deg_s(p1, n)
                        P = rep["promised_in_frame_pct"]
                        fan.append({"seg": seg, "aspect": an, "cuts": len(cp.cuts), "whole": rep["all_promised_in_frame_pct"],
                                    "head_toes": min(P["head_top"], P["toe_L"], P["toe_R"]), "max_deg_s": float(w.max()),
                                    "deterministic": same, "seconds": dt, "size": rep["frame_height_in_body_heights"]})
                        # 正面固定 baseline on the same dance
                        pf = write_vmd(front_fixed(dance, rig, n), work / "ff.vmd")
                        rep = framing(sample_camera(read_vmd(pf), n), tr.points, asp, H, shots=[{"start_s": 0, "end_s": 1e9, "shot": "fancam"}])
                        P = rep[0]["promised_in_frame_pct"]
                        ff.append({"seg": seg, "aspect": an, "whole": rep[0]["all_promised_in_frame_pct"],
                                   "head_toes_min": min(P["head_top"], P["toe_L"], P["toe_R"]),
                                   "size": rep[0]["frame_height_in_body_heights"]})

        def pool(label, kinds, aspect=None):
            sel = [r for r in rows if r["label"] == label and r["kind"] in kinds and (aspect is None or r["aspect"] == aspect)]
            if not sel:
                return None
            fr = np.array([r["frames"] for r in sel], float)
            al = np.array([r["all"] for r in sel], float)
            return len(sel), float((fr * al).sum() / fr.sum()), float(al.min()), int((al < (90 if "medium" in kinds else 95)).sum())

        print("\nAcceptance configurations (hero segment): per shot, before -> after")
        for style, seed, an in (("cute", 0, "9:16"), ("energetic", 1, "16:9")):
            print(f"  {style} seed {seed} {an}")
            for label in ("before", "after"):
                for r in rows:
                    if (r["seg"], r["style"], r["seed"], r["aspect"], r["label"]) == ("hero 3.0+12.5 s", style, seed, an, label):
                        print(f"    {label:6s} {r['kind']:9s} {r['start']:6.2f}-{r['end']:6.2f}s all {r['all']:5.1f}% "
                              f"{r['pts']}  eye >= 0.1H in {100 * r['eye_ok'] / max(r['frames'], 1):.0f}% (min {r['eye_min_H']:.2f} H)")
        for label in ("before", "after"):
            sel = [r for r in rows if r["label"] == label]
            fr = sum(r["frames"] for r in sel)
            print(f"camera eye >= 0.1 H above the floor ({label}): {100 * sum(r['eye_ok'] for r in sel) / fr:.2f}% of "
                  f"{fr} frames, lowest {min(r['eye_min_H'] for r in sel):.3f} H")
        print(f"\nFraming bench ({len(rows) // 2} shots per side; configs: {', '.join(segments)} x styles {styles} x seeds "
              f"{seeds} x aspects {list(aspects)}); all promised points in frame, frame-weighted %")
        print(f"{'shot type':18s} {'aspect':6s} {'before: shots, mean%, min%, fails':36s} after")
        for kinds, name in ((FULL, "wide/full/low/high"), (("medium",), "medium"), (("close",), "close")):
            for an in [None] + list(aspects):
                b, af = pool("before", kinds, an), pool("after", kinds, an)
                if b:
                    print(f"{name:18s} {an or 'all':6s} {b[0]:3d} {b[1]:6.1f} {b[2]:6.1f} {b[3]:3d}                    "
                          f"{af[0]:3d} {af[1]:6.1f} {af[2]:6.1f} {af[3]:3d}")
        for kind in FULL:
            b, af = pool("before", (kind,)), pool("after", (kind,))
            if b:
                print(f"  {kind:16s} all    {b[0]:3d} {b[1]:6.1f} {b[2]:6.1f} {b[3]:3d}                    {af[0]:3d} {af[1]:6.1f} {af[2]:6.1f} {af[3]:3d}")
        for label in ("before", "after"):
            med = [r for r in rows if r["label"] == label and r["kind"] == "medium"]
            hands = [(r["pts"].get(h), r["raised"]) for r in med for h in ("hand_L", "hand_R") if h in r["pts"]]
            print(f"medium, raised hands in frame ({label}): " +
                  (", ".join(f"{v:.0f}%" for v, _ in hands) if hands else "no raised-hand frames in medium shots"))
        def size(label, kind):
            xs = [r["size"] for r in rows if r["label"] == label and r["kind"] == kind]
            return f"{np.median(xs):.2f}" if xs else "-"

        print("frame height in body heights at the hips, median per shot (bigger = smaller dancer), before -> after: "
              + ", ".join(f"{k} {size('before', k)} -> {size('after', k)}" for k in FULL + ("medium", "close")))
        print("\nfancam (직캠) vs 正面固定 baseline (vmd-camera-generator front-fixed, re-implemented), same dances")
        print(f"{'':10s} {'aspect':6s} {'n':>3s} {'cuts':>5s} {'whole body % mean/min':>22s} {'head+toes % min':>16s} "
              f"{'max deg/s':>10s} {'frame/body':>10s} {'same bytes':>10s}")
        for an in aspects:
            fa = [f for f in fan if f["aspect"] == an]
            fb = [f for f in ff if f["aspect"] == an]
            print(f"{'fancam':10s} {an:6s} {len(fa):3d} {sum(f['cuts'] for f in fa):5d} "
                  f"{np.mean([f['whole'] for f in fa]):12.1f} / {min(f['whole'] for f in fa):5.1f} "
                  f"{min(f['head_toes'] for f in fa):16.1f} {max(f['max_deg_s'] for f in fa):10.2f} "
                  f"{np.median([f['size'] for f in fa]):10.2f} {str(all(f['deterministic'] for f in fa)):>10s}")
            print(f"{'正面固定':8s} {an:6s} {len(fb):3d} {0:5d} {np.mean([f['whole'] for f in fb]):12.1f} / "
                  f"{min(f['whole'] for f in fb):5.1f} {min(f['head_toes_min'] for f in fb):16.1f} {0.0:10.2f} "
                  f"{np.median([f['size'] for f in fb]):10.2f} {'-':>10s}")
        print(f"fancam angular-speed cap {FANCAM_MAX_DEG_PER_S} deg/s; generation {np.mean([f['seconds'] for f in fan]):.2f} s per take")
        print(f"\nbench wall time {time.time() - t_all:.1f} s")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true", help="hero segment, cute, seed 0 only")
    run(ap.parse_args().quick)
