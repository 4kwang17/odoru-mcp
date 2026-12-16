"""Song -> lipsync.vmd (あ/い/う/え/お vowel morphs + まばたき blinks + optional expression cues).

Pipeline (idea after audio2vmd, reimplemented from scratch - audio2vmd ships
no licence):
  1. vocal stem: Demucs htdemucs if installed (``pip install odoru-mcp[vocals]``),
     else a DSP fallback: harmonic/percussive split, centre-panned mask, band-pass.
  2. per 10 ms: LPC formants F1/F2 -> nearest Japanese vowel prototype,
     speaker-normalised by the median F2.
  3. mouth openness from the vocal stem's loudness; vowel x openness -> morph weights.
  4. blinks every 2.5-5.5 s (seeded), expression cues from the caller or a
     light smile on chorus sections by default.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

from .audio import load_audio
from .vmd import Motion, MorphKey, reduce_keys, write_vmd

VOWELS = ["a", "i", "u", "e", "o"]
MORPH_CANDIDATES = {
    "a": ["あ", "ア", "a", "A"],
    "i": ["い", "イ", "i", "I"],
    "u": ["う", "ウ", "u", "U"],
    "e": ["え", "エ", "e", "E"],
    "o": ["お", "オ", "o", "O"],
    "blink": ["まばたき", "瞬き", "blink", "Blink"],
}
EMOTION_MORPHS = {
    "smile": ["にっこり", "笑い", "にこにこ", "smile"],
    "joy": ["にこにこ", "笑い", "にっこり"],
    "sad": ["困る", "悲しい"],
    "angry": ["怒り"],
    "surprised": ["びっくり", "驚き"],
    "wink": ["ウィンク", "ウィンク２"],
}
# (F1, F2) Hz, rough Japanese vowel targets for a mid-range voice
PROTOTYPES = np.array([[780, 1300], [320, 2350], [360, 1450], [520, 1950], [520, 900]], dtype=np.float64)
VOWEL_GAIN = np.array([1.0, 0.65, 0.7, 0.8, 0.9])


def resolve_morphs(model_morphs: list[str] | None) -> tuple[dict[str, str], list[str]]:
    names, missing = {}, []
    for key, cands in MORPH_CANDIDATES.items():
        if model_morphs is None:
            names[key] = cands[0]
            continue
        hit = next((c for c in cands if c in model_morphs), None)
        if hit:
            names[key] = hit
        else:
            missing.append(key)
    return names, missing


def vocal_stem(path: str | Path, method: str = "auto", start: float = 0.0, duration: float | None = None,
               sr: int = 16000) -> tuple[np.ndarray, int, str]:
    """Return (mono vocal signal, sr, method actually used). Demucs stems are cached in $ODORU_HOME/stems
    (default ~/.cache/odoru/stems)."""
    if method in ("auto", "demucs"):
        from .blender import odoru_home

        p = Path(path).resolve()
        st = p.stat()
        key = hashlib.sha1(f"{p}|{st.st_mtime}|{st.st_size}|{start}|{duration}|{sr}".encode()).hexdigest()[:16]
        cache = odoru_home() / "stems" / f"{key}.npy"
        if cache.exists():
            return np.load(cache), sr, "demucs"
        try:
            y = _demucs_vocals(path, start, duration, sr)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, y.astype(np.float32))
            return y, sr, "demucs"
        except ImportError:
            if method == "demucs":
                raise RuntimeError("Demucs not installed: pip install 'odoru-mcp[vocals]' (or uvx --with demucs)")
    if method == "none":
        return load_audio(path, sr=sr, start=start, duration=duration), sr, "none"
    return _dsp_vocals(path, start, duration, sr), sr, "dsp"


def _demucs_vocals(path, start, duration, sr) -> np.ndarray:
    import torch  # noqa: F401  (ImportError -> fallback)
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    model = get_model("htdemucs")
    model.eval()
    wav = load_audio(path, sr=model.samplerate, mono=False, start=start, duration=duration)
    import torch as T

    x = T.from_numpy(wav).float()
    ref = x.mean(0)
    x = (x - ref.mean()) / (ref.std() + 1e-8)
    device = os.environ.get("ODORU_DEMUCS_DEVICE") or ("cuda" if T.cuda.is_available() else "cpu")
    with T.no_grad():
        out = apply_model(model, x[None], device=device, split=True, overlap=0.25, progress=False)[0]
    voc = out[model.sources.index("vocals")].mean(0).numpy()
    import librosa

    return librosa.resample(voc.astype(np.float32), orig_sr=model.samplerate, target_sr=sr)


def _dsp_vocals(path, start, duration, sr) -> np.ndarray:
    import librosa

    st = load_audio(path, sr=sr, mono=False, start=start, duration=duration)
    L = librosa.stft(st[0], n_fft=1024, hop_length=256)
    R = librosa.stft(st[1], n_fft=1024, hop_length=256)
    M = 0.5 * (L + R)
    S = 0.5 * (L - R)
    H, _P = librosa.decompose.hpss(M, margin=(1.0, 2.0))
    # lead vocals are usually panned dead centre: keep bins whose side energy is small vs mid
    center = np.clip(1.0 - 3.0 * np.abs(S) / (np.abs(M) + 1e-9), 0.0, 1.0) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)
    band = ((freqs > 180) & (freqs < 4000)).astype(np.float64)[:, None]
    V = H * center * band
    return librosa.istft(V, hop_length=256, length=st.shape[1]).astype(np.float32)


def _formants(y: np.ndarray, sr: int, hop: int, win: int, order: int = 16) -> tuple[np.ndarray, np.ndarray]:
    import librosa

    n = 1 + max(0, (len(y) - win)) // hop
    F = np.full((n, 2), np.nan)
    w = np.hamming(win)
    pre = np.append(y[0], y[1:] - 0.97 * y[:-1])
    for i in range(n):
        seg = pre[i * hop : i * hop + win]
        if len(seg) < win or np.sqrt(np.mean(seg ** 2)) < 1e-4:
            continue
        try:
            a = librosa.lpc((seg * w).astype(np.float64), order=order)
        except Exception:
            continue
        r = np.roots(a)
        r = r[np.imag(r) > 0.01]
        f = np.angle(r) * sr / (2 * np.pi)
        bw = -sr / np.pi * np.log(np.abs(r) + 1e-12)
        keep = (f > 200) & (f < 3800) & (bw < 600)
        f = np.sort(f[keep])
        if len(f) >= 2:
            f1 = f[0] if f[0] < 1100 else np.nan
            rest = f[1:] if f[0] < 1100 else f
            f2 = rest[(rest > 650) & (rest < 3300)]
            F[i] = [f1, f2[0] if len(f2) else np.nan]
    rms = np.array([np.sqrt(np.mean(y[i * hop : i * hop + win] ** 2)) if i * hop + win <= len(y) else 0.0
                    for i in range(n)])
    return F, rms


def analyse_vowels(y: np.ndarray, sr: int, fps: float = 30.0) -> dict:
    """Per video frame: openness (0..1), vowel index (0..4), confidence."""
    hop = int(sr * 0.01)
    win = int(sr * 0.03)
    F, rms = _formants(y, sr, hop, win)
    db = 20 * np.log10(rms + 1e-9)
    ref = np.percentile(db[rms > 0], 98) if np.any(rms > 0) else -20
    open_ = np.clip((db - (ref - 32)) / 26.0, 0, 1)
    open_ = uniform_filter1d(open_, 3)
    voiced = ~np.isnan(F).any(axis=1) & (open_ > 0.08)
    # speaker normalisation by median F2, only when there is enough varied singing to estimate it
    scale = 1.0
    if voiced.sum() > 150:
        lf2 = np.log(F[voiced, 1])
        if np.subtract(*np.percentile(lf2, [75, 25])) > 0.2:
            scale = float(np.clip(np.exp(np.median(lf2)) / np.median(PROTOTYPES[:, 1]), 0.8, 1.25))
    proto = np.log(PROTOTYPES * scale)
    lf = np.log(np.where(np.isnan(F), 1.0, F))
    d = np.sqrt(((lf[:, None, 0] - proto[None, :, 0]) / 0.28) ** 2 + ((lf[:, None, 1] - proto[None, :, 1]) / 0.2) ** 2)
    vowel = np.argmin(d, axis=1)
    conf = np.exp(-np.min(d, axis=1) ** 2 / 2)
    vowel = np.where(voiced, vowel, -1)
    # hold the last vowel through short unvoiced gaps, median-smooth ~70 ms
    last = 0
    for i in range(len(vowel)):
        if vowel[i] < 0:
            vowel[i] = last
        else:
            last = vowel[i]
    vowel = median_filter(vowel, size=7, mode="nearest")
    # 100 Hz -> video fps
    t_src = np.arange(len(open_)) * hop / sr + win / (2 * sr)
    n_out = int(np.ceil(len(y) / sr * fps)) + 1
    t_out = np.arange(n_out) / fps
    open_v = np.interp(t_out, t_src, open_)
    idx = np.clip(np.searchsorted(t_src, t_out), 0, len(t_src) - 1)
    return {"openness": open_v, "vowel": vowel[idx], "confidence": conf[idx], "voiced_ratio": float(voiced.mean()),
            "speaker_scale": scale}


def blink_frames(n: int, fps: float = 30.0, seed: int = 0, every: tuple[float, float] = (2.5, 5.5)) -> np.ndarray:
    rng = np.random.default_rng(seed + 7)
    w = np.zeros(n)
    t = rng.uniform(0.8, every[1])
    shape = np.array([0.35, 0.85, 1.0, 0.7, 0.3])
    while t * fps < n - 6:
        f0 = int(t * fps)
        w[f0 : f0 + len(shape)] = np.maximum(w[f0 : f0 + len(shape)], shape[: max(0, min(len(shape), n - f0))])
        t += rng.uniform(*every)
        if rng.random() < 0.12:  # occasional double blink
            f1 = f0 + 8
            if f1 + len(shape) < n:
                w[f1 : f1 + len(shape)] = np.maximum(w[f1 : f1 + len(shape)], shape)
    return w


def make_lipsync(song: str | Path, out: str | Path, model_morphs: list[str] | None = None, method: str = "auto",
                 gain: float = 1.0, blink: bool = True, seed: int = 0, start: float = 0.0,
                 duration: float | None = None, expressions: list[dict] | None = None,
                 sections: list[dict] | None = None, fps: float = 30.0, model_name: str = "",
                 vocals_path: str | Path | None = None) -> dict:
    if vocals_path:  # caller already has the a cappella / vocal stem: skip separation
        y, sr, used = load_audio(vocals_path, sr=16000, start=start, duration=duration), 16000, "given stem"
    else:
        y, sr, used = vocal_stem(song, method=method, start=start, duration=duration)
    va = analyse_vowels(y, sr, fps)
    n = len(va["openness"])
    names, missing = resolve_morphs(model_morphs)
    weights = np.zeros((n, 5))
    op = np.clip(va["openness"] * gain, 0, 1)
    for k in range(5):
        weights[:, k] = np.where(va["vowel"] == k, op * VOWEL_GAIN[k], 0.0)
    # 2-frame crossfade so vowel switches are not instant
    weights = uniform_filter1d(weights, 3, axis=0)
    tracks: dict[str, np.ndarray] = {}
    for k, v in enumerate(VOWELS):
        if v in names:
            tracks[names[v]] = weights[:, k]
    if blink and "blink" in names:
        tracks[names["blink"]] = blink_frames(n, fps, seed)
    expr_used = []
    cues = expressions
    if cues is None and sections:
        cues = [{"start": s["start"], "end": s["end"], "emotion": "smile", "weight": 0.45}  # already clip-relative
                for s in sections if s.get("label") == "chorus"]
    for c in cues or []:
        cands = EMOTION_MORPHS.get(str(c.get("emotion", "")).lower(), [])
        if c.get("morph"):
            cands = [c["morph"]] + cands
        hit = next((m for m in cands if model_morphs is None or m in model_morphs), None)
        if not hit:
            continue
        a, b = float(c.get("start", 0)), float(c.get("end", 0))
        w = float(c.get("weight", 0.6))
        t = np.arange(n) / fps
        env = np.clip(np.minimum((t - a) / 0.3, (b - t) / 0.3), 0, 1) * w
        tracks[hit] = np.maximum(tracks.get(hit, np.zeros(n)), env)
        expr_used.append({"morph": hit, "start": a, "end": b, "weight": w})
    m = Motion(model_name=model_name)
    for name, w in tracks.items():
        for i in reduce_keys(w[:, None], 0.02, max_gap=60):
            m.morphs.append(MorphKey(name, int(i), float(np.clip(w[i], 0, 1))))
    write_vmd(m, out)
    counts = np.bincount(va["vowel"][op > 0.15], minlength=5) if np.any(op > 0.15) else np.zeros(5, int)
    return {
        "lipsync_vmd": str(out),
        "frames": n,
        "morph_keys": len(m.morphs),
        "vocal_separation": used,
        "voiced_ratio": round(va["voiced_ratio"], 3),
        "vowel_histogram": {VOWELS[k]: int(counts[k]) for k in range(5)},
        "morph_names": names,
        "missing_morphs": missing,
        "expressions": expr_used,
    }

