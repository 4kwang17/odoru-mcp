"""One test per rule. Fast, no Blender, no network."""

import pickle

import numpy as np
import pytest

from odoru import quat, smpl
from odoru.demo_assets import _sing, make_mannequin
from odoru.fixups import clamp_limbs, ground_feet
from odoru.motion import BoneMotion
from odoru.pmx import read_pmx
from odoru.retarget import retarget
from odoru.rig import Rig
from odoru.terms import scan_model_terms
from odoru.vmd import BoneKey, CameraKey, Motion, MorphKey, read_vmd, write_vmd


@pytest.fixture(scope="module")
def mannequin(tmp_path_factory):
    p = make_mannequin(tmp_path_factory.mktemp("m") / "mannequin.pmx")
    m = read_pmx(p)
    return p, m, Rig.from_pmx(m)


def test_vmd_roundtrip_sjis_names_and_quaternions(tmp_path):
    m = Motion("おどるマネキン")
    m.bones.append(BoneKey("左つま先ＩＫ", 12, (1.0, 2.0, -3.0), (0.1, 0.2, 0.3, 0.927)))
    m.morphs.append(MorphKey("まばたき", 5, 0.75))
    m.cameras.append(CameraKey(7, -40.0, (0, 10, 0), (-0.1, 0.5, 0.0), 30))
    back = read_vmd(write_vmd(m, tmp_path / "x.vmd"))
    assert back.bones[0].name == "左つま先ＩＫ" and back.bones[0].frame == 12
    assert np.allclose(back.bones[0].rotation, (0.1, 0.2, 0.3, 0.927), atol=1e-6)
    assert back.morphs[0].name == "まばたき" and back.cameras[0].distance == -40.0


def test_pmx_writer_reader_roundtrip(mannequin):
    _, m, rig = mannequin
    assert not rig.missing_required()
    assert {"あ", "い", "う", "え", "お", "まばたき"} <= set(m.morph_names())
    ik = m.bones[m.bone_index("左足ＩＫ")]
    assert ik.is_ik and m.bones[ik.ik_target].name == "左足首" and len(ik.ik_links) == 2
    assert len(m.rigid_bodies) == 28 and len(m.joints) == 20


def test_retarget_tpose_to_apose_and_handedness(mannequin):
    _, _, rig = mannequin
    n = 2
    local = np.tile(quat.IDENTITY, (n, 24, 1))
    trans = np.tile([0, smpl.STAND_PELVIS, 0], (n, 1)).astype(float)
    # frame 1: SMPL left arm swung forward (+Z in SMPL = the body's front)
    local[1, smpl.J["l_shoulder"]] = quat.from_axis_angle(np.array([0, 1.0, 0]), -np.pi / 2)
    bm = retarget(local, trans, rig)
    wp, _ = rig.fk(bm.rot, bm.pos, n)
    arm, elbow = rig.idx("arm_L"), rig.idx("elbow_L")
    d0 = wp[0, elbow] - wp[0, arm]
    d1 = wp[1, elbow] - wp[1, arm]
    assert d0[0] > 0 and abs(d0[1]) < 0.05 * np.linalg.norm(d0)  # T-pose: left arm horizontal toward +X
    assert d1[2] < -0.9 * np.linalg.norm(d1)  # forward in MMD is -Z


def test_foot_grounding_pins_sliding_contact(mannequin):
    _, _, rig = mannequin
    n = 30
    bm = BoneMotion(n=n)
    ik = rig.names[rig.idx("legik_L")]
    pos = np.zeros((n, 3))
    pos[:, 0] = np.linspace(0, 0.12, n)  # slow slide on the floor
    bm.pos[ik] = pos
    bm.rot[ik] = np.tile(quat.IDENTITY, (n, 1))
    ground_feet(bm, rig, lower_center=False)
    assert np.ptp(bm.pos[ik][:, 0]) < 1e-6


def test_clamp_keeps_upper_arm_out_of_torso(mannequin):
    _, _, rig = mannequin
    n = 1
    bm = BoneMotion(n=n)
    d = rig.bone_dir("arm_L", "elbow_L")
    bm.rot[rig.names[rig.idx("arm_L")]] = quat.between(d, np.array([-0.3, -1.0, 0.0]))[None]  # into the body
    clamp_limbs(bm, rig)
    _, wr = rig.fk(bm.rot, bm.pos, n)
    dn = quat.rotate(wr[0, rig.idx("arm_L")], d)
    assert dn[0] / np.linalg.norm(dn) >= np.sin(np.radians(12)) - 1e-6


def test_beat_tracking_on_click_track(tmp_path):
    import wave

    sr, bpm = 22050, 120
    y = np.zeros(sr * 12)
    for k, t in enumerate(np.arange(0.5, 12, 60 / bpm)):
        i = int(t * sr)
        click = np.sin(2 * np.pi * (60 if k % 4 == 0 else 50) * np.arange(2000) / sr) * np.exp(-np.arange(2000) / 300)
        y[i:i + 2000] += click
    with wave.open(str(tmp_path / "c.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((y / np.abs(y).max() * 20000).astype("<i2").tobytes())
    from odoru.audio import analyze

    a = analyze(tmp_path / "c.wav")
    assert abs(a["bpm"] - 120) < 3


def test_formant_vowel_classifier():
    from odoru.demo_assets import SR
    from odoru.lipsync import VOWELS, analyse_vowels

    import librosa

    for v in ("a", "u", "o"):
        y = librosa.resample(_sing(v, 196.0, 1.0).astype(np.float32), orig_sr=SR, target_sr=16000)
        va = analyse_vowels(y, 16000)
        voiced = va["openness"] > 0.3
        assert np.bincount(va["vowel"][voiced], minlength=5).argmax() == VOWELS.index(v)


def test_terms_scanner_reads_legacy_encodings(tmp_path):
    model = tmp_path / "m.pmx"
    model.write_bytes(b"PMX ")
    (tmp_path / "利用規約.txt").write_bytes("・AI学習への利用は禁止します\n・動画投稿OK".encode("cp932"))
    (tmp_path / "kiyaku.txt").write_bytes("再配布禁止。商用利用不可。".encode("cp932"))  # even length, no kana
    (tmp_path / "说明.txt").write_bytes("本模型禁止用于AI训练，禁止二次分发。".encode("gbk"))
    r = scan_model_terms(model)
    assert {f["encoding"] for f in r["files_scanned"]} == {"cp932", "gb18030"}
    quotes = [q["quote"] for q in r["quotes"]]
    assert any("AI学習" in q for q in quotes) and "再配布禁止。" in quotes and any("二次分发" in q for q in quotes)


def test_procedural_groove_dips_on_the_beat():
    from odoru.dance.procedural import MOVES

    b = np.linspace(0, 4, 241)
    p = MOVES["groove"].fn(b, 0.8)
    lows = b[np.r_[False, (p.root[1:-1, 1] < p.root[:-2, 1]) & (p.root[1:-1, 1] <= p.root[2:, 1]), False]]
    assert np.allclose(lows, np.round(lows), atol=0.05)


def test_camera_cuts_on_the_drop():
    from odoru.camera import plan_shots

    beats = list(np.arange(0, 30, 0.5))
    a = {"beats": beats, "bpm": 120, "downbeats": beats[::4], "drops": [16.0], "beat_energy": [0.5] * len(beats)}
    shots = plan_shots(a, n_frames=900)
    assert any(abs(s["start"] - 16.0) < 1e-6 and s["shot"] == "close" for s in shots)


def test_smpl_file_import_edge_layout(tmp_path, mannequin):
    p, _, _ = mannequin
    n = 90
    poses = np.zeros((n, 72))
    poses[:, 3 * smpl.J["l_shoulder"] + 2] = -1.2  # arms down
    trans = np.tile([0.0, 0.95, 0.0], (n, 1))
    with open(tmp_path / "edge.pkl", "wb") as f:
        pickle.dump({"smpl_poses": poses, "smpl_trans": trans}, f)
    q, t, fps = smpl.load_smpl_motion(tmp_path / "edge.pkl", fps=60)
    assert fps == 30 and len(q) == 45 and q.shape[1:] == (24, 4)
