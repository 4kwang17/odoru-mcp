"""Bring-your-own-motion rules: Bezier-aware sampling, lossless render passthrough, motion fix-ups applied once,
safe SMPL pickles, smpl_fps through run_pipeline, ODORU_HOME caches. Fast, no Blender (run_job is stubbed)."""

import pickle
import wave

import numpy as np
import pytest

from odoru import api, blender, quat
from odoru.demo_assets import make_mannequin
from odoru.pmx import read_pmx
from odoru.rig import Rig
from odoru.vmd import (EASE_IN_OUT, BoneKey, CameraKey, IKKey, LightKey, Motion, MorphKey, ShadowKey, bone_interp,
                       camera_interp, read_vmd, sample_bone_tracks, write_vmd)

WARM = 60


class _StopBeforeBlender(Exception):
    pass


def _no_blender(cfg, **_):
    raise _StopBeforeBlender(cfg)


@pytest.fixture(scope="module")
def mannequin(tmp_path_factory):
    p = make_mannequin(tmp_path_factory.mktemp("m") / "mannequin.pmx")
    return p, Rig.from_pmx(read_pmx(p))


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("ODORU_HOME", str(tmp_path / "odoru_home"))
    return tmp_path / "odoru_home"


def _click_song(path, seconds=4.0, bpm=120, sr=22050):
    y = np.zeros(int(sr * seconds))
    for t in np.arange(0.25, seconds, 60 / bpm):
        i = int(t * sr)
        y[i:i + 800] += np.sin(2 * np.pi * 70 * np.arange(800) / sr) * np.exp(-np.arange(800) / 200)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((y / np.abs(y).max() * 20000).astype("<i2").tobytes())
    return path


def _bezier_reference(a, x1, y1, x2, y2):
    """Independent evaluation: dense parametric curve, then By at Bx = a."""
    s = np.linspace(0, 1, 200001)
    u = 1 - s
    bx = 3 * u * u * s * x1 + 3 * u * s * s * x2 + s ** 3
    by = 3 * u * u * s * y1 + 3 * u * s * s * y2 + s ** 3
    return float(np.interp(a, bx, by))


def test_sampling_follows_vmd_bezier_handles():
    m = Motion()
    eased = bone_interp({"x": EASE_IN_OUT, "r": EASE_IN_OUT})
    turn = tuple(quat.from_axis_angle(np.array([0, 1.0, 0]), np.pi / 2))
    m.bones += [BoneKey("センター", 0, (0, 0, 0)), BoneKey("センター", 30, (10.0, 0, 0), turn, eased),
                BoneKey("首", 0, (0, 0, 0)), BoneKey("首", 30, (0, 6.0, 0))]  # default handles = linear
    P, R = sample_bone_tracks(m, 31)["センター"]
    x1, y1, x2, y2 = (v / 127 for v in EASE_IN_OUT)
    for f in (6, 10):
        ref = _bezier_reference(f / 30, x1, y1, x2, y2)
        assert abs(P[f, 0] / 10.0 - ref) < 1e-3 and abs(P[f, 0] / 10.0 - f / 30) > 0.05
        assert abs(quat.angle_of(R[f]) / (np.pi / 2) - ref) < 1e-3
    lin = sample_bone_tracks(m, 31)["首"][0][:, 1]
    assert np.abs(lin - np.arange(31) / 30 * 6.0).max() < 1e-12  # linear handles: exactly as before


def _fixture_vmds(d):
    """A human-authored-style dance (Bezier handles, IK off then on, show key, a morph) and a camera VMD
    with Bezier camera handles, light and self-shadow keys."""
    dance = Motion("user model")
    curves = [{"x": (90, 10, 30, 120), "r": (64, 0, 64, 127)}, {"y": (10, 90, 110, 40), "r": (0, 64, 127, 64)},
              {"z": (127, 0, 0, 127)}, {}]
    for i, f in enumerate((0, 12, 25, 41)):
        q = tuple(quat.from_axis_angle(np.array([1.0, 0, 0]), 0.3 * i))
        dance.bones.append(BoneKey("センター", f, (0.5 * i, 0.2 * i, -0.1 * i), q, bone_interp(curves[i % 4])))
        dance.bones.append(BoneKey("左腕", f + 3, (0, 0, 0), q, bone_interp(curves[(i + 1) % 4])))
    dance.bones.append(BoneKey("右腕", 17, (0, 0, 0), (0, 0, 0.2, 0.98), bone_interp(curves[1])))  # first keyed late
    dance.iks += [IKKey(0, True, [("左足ＩＫ", False), ("右足ＩＫ", False)]),
                  IKKey(30, True, [("左足ＩＫ", True), ("右足ＩＫ", True)]), IKKey(45, False, [])]
    dance.morphs += [MorphKey("まばたき", 5, 1.0), MorphKey("まばたき", 9, 0.0)]
    cam = Motion("カメラ・照明")
    for i, f in enumerate((0, 20, 40)):
        cam.cameras.append(CameraKey(f, -30.0 - i, (0, 10 + i, 0), (0.1 * i, 0.2, 0), 30 + i,
                                     interp=camera_interp({"x": (100, 5, 20, 127), "d": (64, 0, 64, 127)})))
    cam.lights += [LightKey(0, (0.6, 0.6, 0.6), (-0.5, -1.0, 0.5)), LightKey(24, (0.9, 0.5, 0.4), (0.3, -1.0, 0.2))]
    cam.shadows += [ShadowKey(0, 1, 0.0044), ShadowKey(30, 2, 0.0123)]
    return write_vmd(dance, d / "user_dance.vmd"), write_vmd(cam, d / "user_camera.vmd")


def _song(keys, attrs, shift=WARM):
    """Keys at or after the pre-roll, moved back to song time, as sortable tuples."""
    return sorted((k.frame - shift, *(getattr(k, a) for a in attrs)) for k in keys if k.frame >= shift)


def test_render_keeps_bezier_and_ik_keys_of_user_vmd(tmp_path, mannequin, home, monkeypatch):
    model, rig = mannequin
    dance_p, cam_p = _fixture_vmds(tmp_path)
    song = _click_song(tmp_path / "song.wav")
    monkeypatch.setattr(blender, "run_job", _no_blender)
    with pytest.raises(_StopBeforeBlender) as stop:
        api.render_video(model, song, tmp_path / "v.mp4", dance_vmd=dance_p, camera_vmd=cam_p)
    cfg = stop.value.args[0]
    assert cfg["frame_start"] == WARM and not cfg["fixups"]["foot_grounding"] and not cfg["fixups"]["clamp_limbs"]
    src, out = read_vmd(dance_p), read_vmd(cfg["dance_vmd"])
    for sec, attrs in (("bones", ("name", "position", "rotation", "interp")), ("iks", ("show", "ik")),
                       ("morphs", ("name", "weight"))):
        assert _song(getattr(out, sec), attrs) == _song(getattr(src, sec), attrs, shift=0), sec
    csrc, cout = read_vmd(cam_p), read_vmd(cfg["camera_vmd"])
    for sec, attrs in (("cameras", ("interp", "fov", "distance")), ("lights", ("color", "direction")),
                       ("shadows", ("mode", "distance"))):
        assert _song(getattr(cout, sec), attrs) == _song(getattr(csrc, sec), attrs, shift=0), sec

    # explicit motion fix-ups still work, as the documented lossy (resampled) path
    with pytest.raises(_StopBeforeBlender) as stop:
        api.render_video(model, song, tmp_path / "v.mp4", dance_vmd=dance_p, fixups={"foot_grounding": True})
    cfg = stop.value.args[0]
    assert cfg["fixups"]["foot_grounding"] and not cfg["fixups"]["clamp_limbs"]
    assert len(read_vmd(cfg["dance_vmd"]).iks) == len(src.iks) + 1  # + the copy at frame 0


def test_preroll_holds_first_pose_of_late_keyed_bone():
    m = Motion()
    pose = tuple(quat.from_axis_angle(np.array([0, 0, 1.0]), 0.8))
    m.bones += [BoneKey("右腕", 30, (0, 0, 0), pose), BoneKey("右腕", 60, (0, 0, 0), (0, 0, 0, 1.0))]
    _, R = sample_bone_tracks(api.preroll_motion(m, WARM, "bones"), WARM + 61)["右腕"]
    # song frames 0..30 must hold the first keyed pose (MMD holds it before the first key), not ramp from rest
    assert quat.angle_of(quat.mul(quat.conj(R[WARM:WARM + 31]), np.asarray(pose))).max() < 1e-6


def test_clamp_does_not_slide_planted_feet(mannequin):
    from odoru.fixups import clamp_limbs
    from odoru.motion import BoneMotion

    _, rig = mannequin
    n = 20
    ikL, ikR = rig.idx("legik_L"), rig.idx("legik_R")
    gap0 = rig.rest[ikL][0] - rig.rest[ikR][0]
    bm = BoneMotion(n=n)
    left = np.zeros((n, 3))
    left[:, 0] = -gap0  # crossed onto the right foot's line
    left[10:, 1] = 0.2 * rig.leg_length()  # planted for 10 frames, then in the air
    bm.pos[rig.names[ikL]], bm.pos[rig.names[ikR]] = left.copy(), np.zeros((n, 3))
    stats = clamp_limbs(bm, rig)
    assert np.array_equal(bm.pos[rig.names[ikL]][:10], left[:10])  # planted: not slid
    assert not np.any(bm.pos[rig.names[ikR]])  # the other foot is planted all along
    wp, _ = rig.fk(bm.rot, bm.pos, n, only={ikL, ikR})
    assert np.all(wp[13:, ikL, 0] - wp[13:, ikR, 0] >= 0.55 * gap0 - 1e-6)  # in the air: pushed out
    assert stats["feet_frames_crossed_on_floor"] == 10


def test_pipeline_applies_motion_fixups_once(tmp_path, mannequin, home, monkeypatch):
    model, _ = mannequin
    song = _click_song(tmp_path / "song.wav")
    calls = []
    real = api.apply_motion_fixups
    monkeypatch.setattr(api, "apply_motion_fixups", lambda *a, **k: calls.append(1) or real(*a, **k))
    monkeypatch.setattr(blender, "run_job", _no_blender)
    with pytest.raises(_StopBeforeBlender) as stop:
        api.run_pipeline(song, model, tmp_path / "out", vocal_separation="none", scale_percent=10, quality="draft",
                         fixups={"foot_grounding": True, "clamp_limbs": True})
    assert len(calls) == 1
    gen, work = read_vmd(tmp_path / "out" / "dance.vmd"), read_vmd(stop.value.args[0]["dance_vmd"])
    attrs = ("name", "position", "rotation", "interp")
    assert _song(work.bones, attrs) == _song(gen.bones, attrs, shift=0)


def test_run_pipeline_passes_smpl_fps(tmp_path, mannequin, home):
    model, _ = mannequin
    song = _click_song(tmp_path / "song.wav", seconds=4.0)
    n = 120  # 2 s at 60 fps, no fps key in the file (AIST++ layout)
    poses = np.zeros((n, 72), np.float32)
    poses[:, 3 * 16 + 2] = np.linspace(-1.2, 0.0, n)
    with open(tmp_path / "aist.pkl", "wb") as f:
        pickle.dump({"smpl_poses": poses, "smpl_trans": np.tile([0, 90.0, 0], (n, 1)).astype(np.float32),
                     "smpl_scaling": np.array([100.0], np.float32), "smpl_loss": 1.0}, f)
    r = api.run_pipeline(song, model, tmp_path / "out", engine="smpl", smpl_motion=str(tmp_path / "aist.pkl"),
                         smpl_fps=60, vocal_separation="none", render=False)
    assert abs(r["dance"]["plan"][0]["motion_frames"] - n / 2) <= 1


class _Exploit:
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        import os

        return os.system, (f"touch {self.marker}",)


def test_smpl_pickle_rejects_code_execution(tmp_path):
    from odoru import smpl

    marker = tmp_path / "pwned"
    with open(tmp_path / "evil.pkl", "wb") as f:
        pickle.dump({"smpl_poses": np.zeros((4, 72)), "x": _Exploit(marker)}, f)
    with pytest.raises(ValueError, match="refusing to unpickle"):
        smpl.load_smpl_motion(tmp_path / "evil.pkl")
    assert not marker.exists()
    with open(tmp_path / "aist.pkl", "wb") as f:  # AIST++ layout: float32 arrays, numpy scaling, float loss
        pickle.dump({"smpl_poses": np.zeros((6, 72), np.float32), "smpl_trans": np.ones((6, 3), np.float32),
                     "smpl_scaling": np.array([93.8], np.float32), "smpl_loss": 1.5}, f, protocol=4)
    q, t, fps = smpl.load_smpl_motion(tmp_path / "aist.pkl", fps=60)
    assert q.shape == (3, 24, 4) and np.allclose(t, 1 / 93.8, atol=1e-6)


def test_caches_honour_odoru_home(tmp_path, monkeypatch):
    from odoru import lipsync

    song = _click_song(tmp_path / "song.wav", seconds=2.0)
    monkeypatch.setattr(lipsync, "_demucs_vocals", lambda *a: np.zeros(16000, np.float32))
    monkeypatch.setenv("ODORU_HOME", str(tmp_path / "oh"))
    api.analyze_song(song)
    lipsync.vocal_stem(song, method="demucs")
    assert len(list((tmp_path / "oh" / "analysis").glob("*.json"))) == 1
    assert len(list((tmp_path / "oh" / "stems").glob("*.npy"))) == 1
    monkeypatch.delenv("ODORU_HOME")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    api.analyze_song(song)
    assert len(list((tmp_path / "home" / ".cache" / "odoru" / "analysis").glob("*.json"))) == 1


def test_partial_fixups_object_does_not_resample_user_vmd(tmp_path, mannequin, home, monkeypatch):
    # bug: server.py dumped the Fixups model with every unset switch filled in as true, so a call that set only a
    # physics switch made render_preview/render_video resample the user's dance VMD (lossy motion fix-ups)
    import anyio
    from mcp.client.client import Client

    from odoru import server

    model, _ = mannequin
    dance_p, _ = _fixture_vmds(tmp_path)
    song = _click_song(tmp_path / "song.wav")
    stub = tmp_path / "bin" / "blender"
    stub.parent.mkdir()
    stub.write_text("#!/bin/sh\necho 'Blender 4.5.18'\n")
    stub.chmod(0o755)
    monkeypatch.setenv("ODORU_BLENDER", str(stub))
    seen = {}

    def fake_render(*a, **k):
        seen["fixups"] = a[13]  # api.render_video's positional `fixups`, as render_preview passes it
        return {"previews": [], "resolution": [1, 1], "seconds": 0.0}

    monkeypatch.setattr(api, "render_video", fake_render)

    async def run():
        async with Client(server.mcp) as c:
            return await c.call_tool("render_preview", {
                "model_path": str(model), "song_path": str(song), "times": [1.0], "out_prefix": str(tmp_path / "pv"),
                "dance_vmd": str(dance_p), "fixups": {"physics_warmup": False}})

    r = anyio.run(run)
    assert not r.is_error, r
    assert seen["fixups"] == {"physics_warmup": False}
