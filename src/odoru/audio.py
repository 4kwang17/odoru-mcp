"""Song analysis: tempo, beats, downbeats, sections, drops, energy (librosa + rules)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np


def ffmpeg_bin() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg not found on PATH (needed to decode audio and mux video)")
    return exe


def load_audio(path: str | Path, sr: int = 22050, mono: bool = True, start: float = 0.0,
               duration: float | None = None) -> np.ndarray:
    """Decode any audio/video file with ffmpeg to float32 (mono (n,) or stereo (2,n))."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    cmd = [ffmpeg_bin(), "-v", "error", "-nostdin"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(path)]
    if duration:
        cmd += ["-t", f"{duration:.3f}"]
    ch = 1 if mono else 2
    cmd += ["-vn", "-ac", str(ch), "-ar", str(sr), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    y = np.frombuffer(raw, dtype=np.float32).copy()
    if not mono:
        y = y.reshape(-1, 2).T
    return y


def _norm(x: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(x, 5), np.percentile(x, 95)
    return np.clip((x - lo) / max(hi - lo, 1e-9), 0, 1)


def analyze(path: str | Path, start: float = 0.0, duration: float | None = None) -> dict:
    import librosa

    sr = 22050
    hop = 512
    y = load_audio(path, sr=sr, start=start, duration=duration)
    dur = len(y) / sr
    if dur < 1.0:
        raise ValueError("audio shorter than 1 s")
    onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    tempo, beat_frames = librosa.beat.beat_track(onset_envelope=onset, sr=sr, hop_length=hop, trim=False)
    tempo = float(np.atleast_1d(tempo)[0])
    beats = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop)
    if len(beats) < 4:  # no clear pulse: fall back to a steady grid
        tempo = tempo or 120.0
        beats = np.arange(0, dur, 60.0 / tempo)

    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    # beat phase check: trackers can lock onto off-beat hats/bass; kicks (30-75 Hz) define the beat
    sub = S[(freqs >= 30) & (freqs < 75)].sum(axis=0)
    sub_on = np.maximum(0, np.diff(sub, prepend=sub[:1]))
    sub_on = np.maximum.reduce([sub_on, np.roll(sub_on, 1), np.roll(sub_on, -1)])
    period = float(np.median(np.diff(beats))) if len(beats) > 1 else 60.0 / tempo

    def kick_at(times):
        fr = np.clip(librosa.time_to_frames(times, sr=sr, hop_length=hop), 0, len(sub_on) - 1)
        return float(sub_on[fr].mean()) if len(fr) else 0.0

    half = beats + period / 2
    half = half[half < dur]
    if len(half) > 4 and kick_at(half) > 1.3 * kick_at(beats):
        beats = np.concatenate([[beats[0] - period / 2], half]) if beats[0] - period / 2 >= 0 else half
    beat_frames = librosa.time_to_frames(beats, sr=sr, hop_length=hop)

    # downbeat phase: kick accents + harmonic (chord) changes, 4/4 assumed
    low = S[freqs < 150].sum(axis=0)
    low_on = np.maximum(0, np.diff(low, prepend=low[:1]))
    bf = np.clip(librosa.time_to_frames(beats, sr=sr, hop_length=hop), 0, len(low_on) - 1)
    chroma = librosa.feature.chroma_stft(S=S ** 2, sr=sr)
    seg_edges = np.concatenate([[0], bf, [chroma.shape[1]]])
    bchroma = np.stack([chroma[:, a:max(b, a + 1)].mean(axis=1) for a, b in zip(seg_edges[1:-1], seg_edges[2:])], 1)
    bchroma = bchroma / (np.linalg.norm(bchroma, axis=0, keepdims=True) + 1e-9)
    change = np.zeros(len(bf))
    change[1:] = 1 - np.sum(bchroma[:, 1:] * bchroma[:, :-1], axis=0)
    acc = (low_on[bf] / (low_on[bf].max() + 1e-9) + 0.5 * onset[np.clip(bf, 0, len(onset) - 1)] / (onset.max() + 1e-9)
           + 2.0 * change / (change.max() + 1e-9))
    scores = [acc[o::4].mean() if len(acc[o::4]) else 0 for o in range(4)]
    db_off = int(np.argmax(scores))
    downbeats = beats[db_off::4]

    # energy
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop)[0]
    rms_t = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop)
    edges = np.concatenate([beats, [dur]])
    beat_energy = np.array([rms[(rms_t >= a) & (rms_t < b)].mean() if np.any((rms_t >= a) & (rms_t < b)) else 0.0
                            for a, b in zip(edges[:-1], edges[1:])])
    beat_energy_n = _norm(beat_energy) if len(beat_energy) else beat_energy

    # sections: agglomerative clustering on beat-synced chroma+mfcc, snapped to downbeats
    sections = []
    try:
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=hop)
        feat = np.vstack([librosa.util.normalize(chroma, axis=1), librosa.util.normalize(mfcc, axis=1)])
        sync = librosa.util.sync(feat, beat_frames if len(beat_frames) >= 4 else bf, aggregate=np.median)
        k = int(np.clip(round(dur / 20.0), 2, 10))
        k = min(k, sync.shape[1] - 1) if sync.shape[1] > 2 else 1
        bounds_b = librosa.segment.agglomerative(sync, k) if k >= 2 else np.array([0])
        bt = np.concatenate([[0.0], beats])
        cand = sorted({float(bt[min(i, len(bt) - 1)]) for i in bounds_b})
    except Exception:  # very short or odd input
        cand = [0.0]
    snapped = sorted({0.0} | {float(downbeats[np.argmin(np.abs(downbeats - c))]) for c in cand if len(downbeats)})
    snapped = [s for i, s in enumerate(snapped) if i == 0 or s - snapped[i - 1] > 4 * 60.0 / max(tempo, 1)]
    bounds = snapped + [dur]
    for a, b in zip(bounds[:-1], bounds[1:]):
        m = (rms_t >= a) & (rms_t < b)
        sections.append({"start": round(a, 3), "end": round(b, 3), "energy": float(rms[m].mean()) if m.any() else 0.0})
    if sections:
        es = np.array([s["energy"] for s in sections])
        en = (es - es.min()) / max(es.max() - es.min(), 1e-9)
        order = np.argsort(-en)
        for i, s in enumerate(sections):
            s["energy"] = round(float(en[i]), 3)
            if i == 0 and len(sections) > 2 and en[i] < 0.5:
                s["label"] = "intro"
            elif i == len(sections) - 1 and len(sections) > 2 and en[i] < 0.5:
                s["label"] = "outro"
            elif en[i] >= 0.66 or i == order[0]:
                s["label"] = "chorus"
            elif en[i] < 0.33:
                s["label"] = "break"
            else:
                s["label"] = "verse"

    # drops: big energy rise (low band weighted) from the 2 bars before to the 2 bars after a downbeat
    drops = []
    bar = 4 * 60.0 / max(tempo, 1)
    lowband = librosa.util.normalize(low)
    env = 0.6 * rms / max(rms.max(), 1e-9) + 0.4 * lowband / max(lowband.max(), 1e-9)
    cands = []
    for d in downbeats:
        before = env[(rms_t >= d - 2 * bar) & (rms_t < d)]
        after = env[(rms_t >= d) & (rms_t < d + 2 * bar)]
        if len(before) < 4 or len(after) < 4:
            continue
        ratio = after.mean() / max(before.mean(), 1e-6)
        if ratio > 1.6 and after.mean() > np.percentile(env, 60):
            cands.append((ratio, float(d)))
    for ratio, d in sorted(cands, reverse=True):
        if all(abs(d - x) > 4 * bar for x in drops):
            drops.append(d)
    drops.sort()

    return {
        "path": str(path),
        "start": start,
        "duration": round(dur, 3),
        "bpm": round(tempo, 2),
        "beats": [round(float(b), 4) for b in beats],
        "downbeat_offset": db_off,
        "downbeats": [round(float(b), 4) for b in downbeats],
        "beat_energy": [round(float(e), 3) for e in beat_energy_n],
        "sections": sections,
        "drops": [round(d, 3) for d in drops],
    }


def summary(a: dict) -> dict:
    """Compact view for tool output (the full beat lists go to the JSON file)."""
    return {
        "duration_s": a["duration"],
        "bpm": a["bpm"],
        "beats": len(a["beats"]),
        "first_downbeat_s": a["downbeats"][0] if a["downbeats"] else None,
        "sections": a["sections"],
        "drops_s": a["drops"],
    }


def save(a: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(a, ensure_ascii=False, indent=1))
    return path
