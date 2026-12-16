"""Framing solver, fancam, review metrics and the review_take MCP tool. One test per rule; regression tests are
named after the bug they pin. Fast, no Blender, no network."""

import hashlib
import json

import anyio
import numpy as np
import pytest

from odoru import camera, review
from odoru.camera import FANCAM_MAX_DEG_PER_S, Track, make_camera, make_fancam, plan_shots
from odoru.demo_assets import make_mannequin
from odoru.motion import BoneMotion
from odoru.pmx import read_pmx
from odoru.rig import Rig
from odoru.vmd import read_vmd, write_vmd

N = 150


@pytest.fixture(scope="module")
def dancer(tmp_path_factory):
    """Mannequin swaying sideways and bobbing, left hand raised for the second half."""
    p = make_mannequin(tmp_path_factory.mktemp("m") / "mannequin.pmx")
    m = read_pmx(p)
    rig = Rig.from_pmx(m)
    bm = BoneMotion(n=N)
    t = np.arange(N) / 30.0
    pos = np.zeros((N, 3))
    pos[:, 0] = 1.5 * np.sin(2 * np.pi * 0.5 * t)
    pos[:, 1] = -0.4 * (1 - np.cos(2 * np.pi * 2.0 * t))
    bm.pos[rig.name("center")] = pos
    from odoru import quat

    up = np.where(t > 2.5, 1.0, 0.0)[:, None]
    q = quat.from_axis_angle(np.array([0, 0, 1.0]), np.radians(130.0))
    bm.rot[rig.name("arm_L")] = quat.slerp(np.tile(quat.IDENTITY, (N, 1)), np.tile(q, (N, 1)), up[:, 0])
    pts = review.body_points(m, rig, bm)
    H = float(m.positions[:, 1].max())
    return Track(pts["head"], pts["hips"], H, points=pts), pts, H, p, m, rig, bm


def _framing(motion, pts, H, used, aspect, tmp_path):
    cp = review.sample_camera(read_vmd(write_vmd(motion, tmp_path / "cam.vmd")), N)
    return cp, review.framing(cp, pts, aspect, H, shots=used)


def test_low_hero_shot_keeps_feet_in_frame(dancer, tmp_path):
    track, pts, H, *_ = dancer
    shots = [{"start": 0.0, "end": N / 30.0, "shot": "low_hero", "move": "orbit", "yaw": -30.0}]
    m, used = make_camera(track, shots, N, aspect=9 / 16)
    _, rep = _framing(m, pts, H, used, 9 / 16, tmp_path)
    assert min(rep[0]["promised_in_frame_pct"][k] for k in ("head_top", "toe_L", "toe_R")) >= 95.0


def test_low_angle_camera_stays_above_the_floor(dancer, tmp_path):
    # bug: backing a -14 deg camera off along its view axis put it under the stage, which hid the feet
    track, pts, H, *_ = dancer
    shots = [{"start": 0.0, "end": N / 30.0, "shot": "low_hero", "move": "orbit", "yaw": 20.0}]
    m, used = make_camera(track, shots, N, aspect=9 / 16)
    _, rep = _framing(m, pts, H, used, 9 / 16, tmp_path)
    assert rep[0]["camera_under_floor_pct"] == 0.0 and rep[0]["camera_min_height"] >= 0.095 * H  # 0.1 H, keyed


def test_medium_shot_keeps_raised_hand_in_frame(dancer, tmp_path):
    track, pts, H, *_ = dancer
    m, used = make_camera(track, [{"start": 0.0, "end": N / 30.0, "shot": "medium", "move": "drift", "yaw": 10.0}], N,
                          aspect=9 / 16)
    _, rep = _framing(m, pts, H, used, 9 / 16, tmp_path)
    assert rep[0]["promise"]["raised_hand_frames"] > 30 and rep[0]["promised_in_frame_pct"]["hand_L"] >= 90.0


def test_first_cut_lands_on_a_downbeat_when_take_starts_mid_bar():
    # bug: shot lengths were counted in bars from t=0, so a take starting mid-bar cut 152 ms after a beat
    beats = list(np.arange(0.25, 30, 0.5))
    a = {"beats": beats, "bpm": 120, "downbeats": beats[1::4], "drops": [], "beat_energy": [0.5] * len(beats)}
    shots = plan_shots(a, n_frames=600)
    assert all(min(abs(s["start"] - d) for d in a["downbeats"]) < 1e-6 for s in shots[1:])


def test_cut_on_beat_three_after_a_drop_is_not_flagged():
    # bug: cuts were judged against downbeats only, so the planned pull-out half a bar after a drop was an "issue"
    beats = np.arange(0, 8, 0.5)
    on_plan = review.cut_errors([60, 90], beats[::4], beats)  # frames at 30 fps: 2.0 s downbeat, 3.0 s = beat 3
    late = review.cut_errors([64], beats[::4], beats)  # 2.133 s: 133 ms after a beat
    assert review.cut_issues(on_plan) == [] and len(review.cut_issues(late)) == 1


def test_mouth_check_ignores_one_frame_gaps_between_notes():
    # bug: one-frame gaps between sung notes counted as "mouth open during the instrumental"
    vocal = np.ones(120, bool)
    vocal[7::8] = False  # a one-frame gap after every note
    vocal[90:] = False  # instrumental tail
    mouth = vocal.copy()
    mouth[:90] = True  # legato: the mouth stays open across the gaps
    assert review.mouth_report(mouth, vocal)["mouth_open_in_instrumental_pct"] == 0.0
    mouth[100:110] = True  # open during the instrumental is still caught
    assert review.mouth_report(mouth, vocal)["mouth_open_in_instrumental_pct"] > 30.0


def test_vocal_activity_reads_katakana_and_latin_vowel_morphs(tmp_path):
    # bug: api._vocal_activity_from_vmd matched only あいうえお, but make_lipsync writes ア/a/A on models without them
    from odoru import api
    from odoru.vmd import Motion, MorphKey

    for name in ("ア", "a", "A", "お"):
        m = Motion("x")
        m.morphs += [MorphKey(name, 10, 0.0), MorphKey(name, 11, 0.8), MorphKey(name, 19, 0.8), MorphKey(name, 20, 0.0),
                     MorphKey("まばたき", 30, 1.0)]
        act = api._vocal_activity_from_vmd(write_vmd(m, tmp_path / "lip.vmd"), 40)
        assert act[12:19].all() and not act[25:].any(), name


def test_fancam_is_one_uncut_take_that_keeps_the_body_in_frame(dancer, tmp_path):
    track, pts, H, *_ = dancer
    energy = np.linspace(0.0, 1.0, N)
    m1, used = make_fancam(track, N, aspect=9 / 16, seed=3, energy=energy)
    m2, _ = make_fancam(track, N, aspect=9 / 16, seed=3, energy=energy)
    b1, b2 = write_vmd(m1, tmp_path / "a.vmd").read_bytes(), write_vmd(m2, tmp_path / "b.vmd").read_bytes()
    cp, rep = _framing(m1, pts, H, used, 9 / 16, tmp_path)
    _, r, u, f = camera.camera_basis(cp.target, cp.distance, cp.rot)
    R = np.stack([r, u, f], -1)
    ang = np.degrees(np.arccos(np.clip((np.trace(np.einsum("nji,njk->nik", R[:-1], R[1:]), axis1=1, axis2=2) - 1) / 2,
                                       -1, 1))) * 30.0
    assert cp.cuts == [] and len(rep) == 1
    assert rep[0]["all_promised_in_frame_pct"] >= 98.0
    assert hashlib.sha256(b1).digest() == hashlib.sha256(b2).digest()
    assert ang.max() <= FANCAM_MAX_DEG_PER_S + 1e-6


def test_bas_scores_motion_pauses_on_the_beat():
    fps, period = 30.0, 15  # 120 BPM
    t = np.arange(240)
    speed = 1.0 - np.cos(2 * np.pi * t / period)  # zero speed exactly on every beat
    x = np.r_[0.0, np.cumsum(speed[:-1])] / 10.0  # step f -> f+1 has length speed[f] (Bailando's velocity index)
    joints = np.zeros((240, 24, 3))
    joints[..., 0] = x[:, None]
    beats = np.arange(0, 240, period) / fps
    rep = review.beat_report(joints, {"grid": beats}, fps=fps)["grid"]
    assert rep["bas"] > 0.9 and rep["bas_half_beat_shifted"] < 0.2 and rep["bas_random_beats"] < rep["bas"]
    assert rep["phase"]["R"] > 0.9


def test_review_take_over_mcp(dancer, tmp_path):
    from mcp.client.client import Client
    from mcp.server.mcpserver import MCPServer

    from odoru import tools_review
    from odoru.demo_assets import make_song

    track, pts, H, model, m, rig, bm = dancer
    song = make_song(tmp_path / "song.wav")
    dance = write_vmd(bm.to_vmd(m.name), tmp_path / "dance.vmd")
    shots = [{"start": 0.0, "end": 2.0, "shot": "wide", "move": "drift", "yaw": 0.0},
             {"start": 2.0, "end": N / 30.0, "shot": "low_hero", "move": "orbit", "yaw": -30.0}]
    old = Track(track.head, track.hips, H)  # pre-solver framing (no body points)
    old.head, old.hips = track.head, track.hips
    cams = {}
    for name, tr in (("old", old), ("new", track)):
        mo, used = make_camera(tr, shots, N, aspect=9 / 16)
        cams[name] = (write_vmd(mo, tmp_path / f"{name}.vmd"), used)
    server = MCPServer("t")
    tools_review.register(server, None)

    async def run():
        async with Client(server) as c:
            assert "review_take" in {t.name for t in (await c.list_tools()).tools}
            out = {}
            for name, (p, used) in cams.items():
                r = await c.call_tool("review_take", {"song_path": str(song), "model_path": str(model),
                                                      "dance_vmd": str(dance), "camera_vmd": str(p), "shots": used,
                                                      "start": 0.0, "duration": N / 30.0})
                out[name] = r
            bad = await c.call_tool("review_take", {"song_path": str(song), "model_path": str(model),
                                                    "dance_vmd": str(tmp_path / "missing.vmd"), "camera_vmd": str(p)})
            return out, bad

    out, bad = anyio.run(run)
    rep = {k: json.loads(v.content[0].text) for k, v in out.items()}
    assert out["new"].content[1].type == "image" and out["new"].content[1].mime_type == "image/png"
    low = {k: [s for s in r["shots"] if s["kind"] == "low_hero"][0] for k, r in rep.items()}
    assert not low["old"]["promise"]["pass"] and low["new"]["promise"]["pass"]
    assert {"cuts", "feet", "pfc", "beats", "issues"} <= set(rep["new"])
    assert bad.is_error and "dance_vmd not found" in bad.content[0].text


def test_kinematic_beats_land_on_music_beats():
    # the beat-accent warp: the procedural dance's motion pauses (Bailando kinematic beats) sit on the beat grid.
    # Margins are wider than the bench rules: warped 0.77 over the shift, R 0.91; unwarped 0.15 and R 0.28.
    from odoru.dance.procedural import generate

    beats = np.arange(0, 12.5, 60 / 128)
    a = {"beats": list(beats), "bpm": 128.0, "duration": 12.5, "downbeat_offset": 0, "drops": [],
         "beat_energy": [0.5] * len(beats)}
    J = review.smpl_joints(*generate(a, style="energetic", seed=1)[:2])
    rep = review.beat_report(J, {"grid": beats})["grid"]
    assert rep["bas"] - rep["bas_half_beat_shifted"] >= 0.30 and rep["bas"] >= rep["bas_random_beats"] + 0.15
    assert rep["phase"]["R"] >= 0.50 and abs(rep["phase"]["mean_phase_beats"]) <= 0.125
