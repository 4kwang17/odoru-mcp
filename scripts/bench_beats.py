"""Beat bench: do the procedural dance's motion pauses land on the music beats? Bailando's Beat Align Score.

    uv run python scripts/bench_beats.py                          # the dance as shipped (warp strength 0.75)
    uv run python scripts/bench_beats.py --candidate-accent 0     # the unwarped dance of main e976abf
    uv run python scripts/bench_beats.py --select-strength        # jerk only, for the pre-registered strengths

Definition (Siyao et al., "Bailando", CVPR 2022, arXiv:2203.13055, Eq. 15; code: github.com/lisiyao21/Bailando
utils/beat_align_score.py, calc_db + BA): motion beats are the strict local minima (argrelextrema np.less) of the
mean per-joint speed after scipy.ndimage.gaussian_filter(sigma=5 frames) at 60 fps; BAS is the mean over music beats
of exp(-min_d^2 / (2*9)), d in 60 fps frames (sigma 3 frames = 50 ms). Joints: the 24 SMPL joints of the procedural
motion (metres) before retargeting. Settings:

  bailando  60 fps, smoothing 5 frames, sigma 3 frames   Bailando's constants, motion generated at 60 fps
  prereg30  30 fps, smoothing 2.5,      sigma 1.5        the same in time units at odoru's 30 fps (pre-registered)
  light     30 fps, smoothing 1,        sigma 1.5        light smoothing, a sensitivity check only

Controls next to every score: the same motion beats shifted by half a beat period, and random motion beats (same
count, uniform over the clip, mean of 200 draws, one numpy Generator seeded 0 and consumed in a fixed order so the
numbers are reproducible). Beat sources: the tracked beats (odoru's analysis) and the demo song's exact 128 BPM grid
(bar 1 at t = 0 s of the song). Clip: the README hero segment, 3.0 s + 12.5 s; 3 styles x 3 seeds.

Pre-registered rules (docs/features/framing-fancam-review.md, commit cdbff3c), true grid:
  1. mean BAS - mean BAS(shift) >= +0.10 and BAS > BAS(shift) in >= 8/9 runs
  2. mean BAS >= mean BAS(random) + 0.15
  3. vector strength R >= 0.30 with the mean phase within +-0.125 beat of the beat
  4. share of kinematic beats within +-50 ms of a music beat >= 2 x chance (chance = 100 ms / beat period)
Published reference values (AIST++ test set, ground-truth dances): Bailando Table 1 BAS 0.2374 (Bailando 0.2332,
FACT 0.2209); EDGE Table 1 Beat Align. 0.24 (EDGE w=2 0.26, Bailando 0.23, FACT 0.22). EDGE (Tseng et al., CVPR 2023,
Sec. 5) argues the metric is flawed: generated dances beat the ground truth on it, and a valid half-time or double-time
dance scores poorly. Those values are per-clip means over real music and real dancers, not comparable one-to-one with
this synthetic 12.5 s clip; they show the scale of the number, not a target.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import argrelextrema

from odoru import api, review
from odoru.dance import procedural
from odoru.demo_assets import BPM, make_song

START, DUR = 3.0, 12.5
STYLES = ("cute", "cool", "energetic")
SEEDS = (0, 1, 2)
SETTINGS = {"bailando": (60, 5.0, 3.0), "light": (30, 1.0, 1.5), "prereg30": (30, 2.5, 1.5)}
STRENGTHS = (1.0, 0.75, 0.5, 0.25)
JERK_LIMIT = 1.5


def generate(a: dict, style: str, seed: int, fps: float, accent: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """accent None: procedural.generate as shipped. A number: the same plan rendered with the pre-registered warp
    b - s sin(2 pi b)/(2 pi) of the beat index at that strength (0 = the unwarped dance of main e976abf)."""
    if accent is None:
        return procedural.generate(a, style=style, seed=seed, fps=fps)[:2]
    clock = procedural.BeatClock(a["beats"], a.get("bpm", 120))
    n = int(np.ceil(float(a["duration"]) * fps)) + 1
    b = clock.beat_at(np.arange(n) / fps)
    b = b - accent * np.sin(2 * np.pi * b) / (2 * np.pi)
    segs = procedural.plan_choreography(a, style=style, seed=seed)
    return procedural.pose_to_smpl(procedural.render_segments(segs, b))


def joints(a, style, seed, fps, accent, cache) -> np.ndarray:
    k = (style, seed, fps, accent)
    if k not in cache:
        cache[k] = review.smpl_joints(*generate(a, style, seed, fps, accent))
    return cache[k]


def motion_beats(J: np.ndarray, smooth: float) -> np.ndarray:
    vel = np.mean(np.sqrt(np.sum((J[1:] - J[:-1]) ** 2, axis=2)), axis=1)
    return argrelextrema(gaussian_filter(vel, smooth), np.less)[0]


def jerk(J: np.ndarray, fps: float) -> float:
    d3 = J[3:] - 3 * J[2:-1] + 3 * J[1:-2] - J[:-3]
    return float(np.linalg.norm(d3, axis=-1).mean() * fps ** 3)


def table(a: dict, grid: np.ndarray, accent: float, rng: np.random.Generator, cache: dict) -> dict:
    out = {}
    order = [(s, k) for s in ("tracked", "true grid") for k in ("bailando", "light")] + \
            [(s, "prereg30") for s in ("tracked", "true grid")]
    for src, setting in order:
        fps, smooth, sigma = SETTINGS[setting]
        rows, kin_t, beats_all = [], [], None
        for style in STYLES:
            for seed in SEEDS:
                J = joints(a, style, seed, fps, accent, cache)
                kb = motion_beats(J, smooth)
                bt = np.asarray(a["beats"], float) if src == "tracked" else grid
                bt = bt[(bt >= 0) & (bt <= (len(J) - 1) / fps)]
                mbf = np.round(bt * fps)
                per = float(np.median(np.diff(bt))) * fps
                rnd = np.mean([review.bas(mbf, np.sort(rng.uniform(0, len(J) - 1, len(kb))), sigma) for _ in range(200)])
                rows.append((review.bas(mbf, kb, sigma), review.bas(mbf, kb + per / 2, sigma), rnd, len(kb) / len(bt)))
                kin_t.append(kb / fps)
                beats_all = bt
        x = np.array(rows)
        ph = review.phase_stats(np.concatenate(kin_t), beats_all)
        out[(src, setting)] = {"bas": x[:, 0], "shift": x[:, 1], "random": x[:, 2], "kin_per_beat": x[:, 3], "phase": ph}
    return out


def rules(r: dict) -> list[tuple[str, bool, str]]:
    d = r["bas"].mean() - r["shift"].mean()
    wins = int((r["bas"] > r["shift"]).sum())
    ph = r["phase"]
    mp = ph["mean_phase_beats"]
    return [("1 separates from the half-beat shift", d >= 0.10 and wins >= 8, f"diff {d:+.3f}, {wins}/9 runs"),
            ("2 beats random beats by 0.15", r["bas"].mean() >= r["random"].mean() + 0.15,
             f"{r['bas'].mean():.3f} vs {r['random'].mean():.3f} + 0.15"),
            ("3 phase concentrates on the beat", ph["R"] >= 0.30 and mp is not None and abs(mp) <= 0.125,
             f"R {ph['R']:.3f}, mean phase {mp:+.3f} beat"),
            ("4 +-50 ms share >= 2 x chance", ph["within_50ms_pct"] >= 2 * ph["chance_pct"],
             f"{ph['within_50ms_pct']:.1f} % vs 2 x {ph['chance_pct']:.1f} %")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--candidate-accent", type=float, default=None,
                    help="evaluate the beat warp at this strength instead of the shipped dance (0 = unwarped)")
    ap.add_argument("--select-strength", action="store_true", help="print jerk ratios only and pick the strength")
    ap.add_argument("--work", default=None, help="scratch directory (default: a new temp dir, removed at the end)")
    args = ap.parse_args()
    t0 = time.time()
    work = Path(args.work) if args.work else Path(tempfile.mkdtemp(prefix="odoru_bench_beats_"))
    work.mkdir(parents=True, exist_ok=True)
    try:
        song = make_song(work / "odoru_demo_song.wav")
        a = api.analyze_song(song, start=START, duration=DUR, use_cache=False)
        grid = np.arange(0, START + DUR + 4, 60 / BPM) - START
        cache: dict = {}
        base_jerk = np.mean([jerk(joints(a, st, sd, 30, 0.0, cache), 30) for st in STYLES for sd in SEEDS])  # unwarped
        if args.select_strength:
            print(f"mean SMPL-joint jerk, 30 fps, hero segment, 9 runs: baseline {base_jerk:.1f} m/s^3")
            chosen = None
            for s in STRENGTHS:
                j = np.mean([jerk(joints(a, st, sd, 30, s, cache), 30) for st in STYLES for sd in SEEDS])
                ok = j / base_jerk <= JERK_LIMIT
                print(f"  s = {s:4.2f}: {j:8.1f} m/s^3, ratio {j / base_jerk:.3f} {'<=' if ok else '>'} {JERK_LIMIT}")
                if ok and chosen is None:
                    chosen = s
            print(f"selected strength: {chosen}  (largest s with jerk ratio <= {JERK_LIMIT}; no BAS computed)")
            return
        acc = args.candidate_accent
        label = (f"procedural dance as shipped (warp strength {getattr(procedural, 'BEAT_ACCENT', 0.0)})" if acc is None else
                 f"warp strength {acc}" + (" (unwarped, as in main e976abf)" if acc == 0 else ""))
        j = np.mean([jerk(joints(a, st, sd, 30, acc, cache), 30) for st in STYLES for sd in SEEDS])
        print(f"jerk guard: {j:.1f} vs unwarped {base_jerk:.1f} m/s^3, ratio {j / base_jerk:.3f} (limit {JERK_LIMIT})")
        rng = np.random.default_rng(0)
        res = table(a, grid, acc, rng, cache)
        trk = np.asarray(a["beats"], float)
        g = grid[(grid >= trk.min() - 0.3) & (grid <= trk.max() + 0.3)]
        lag = trk[:, None] - g[None]
        lag = lag[np.arange(len(trk)), np.argmin(np.abs(lag), 1)] * 1000
        print(f"\n{label}; hero segment {START} s + {DUR} s, tracked {a['bpm']} BPM vs true {BPM} BPM; tracked beats "
              f"lag the true grid by median {np.median(lag):.1f} ms (mean {lag.mean():.1f}, n = {len(lag)})")
        print(f"{'beats':10s} {'setting':9s} {'odoru BAS (min-max)':22s} {'half-shift':>10s} {'random':>7s} "
              f"{'odoru>shift':>11s} {'kin/beat':>8s} {'R':>6s} {'phase':>6s} {'+-50ms':>7s} {'chance':>6s}")
        for (src, setting), r in res.items():
            ph = r["phase"]
            print(f"{src:10s} {setting:9s} {r['bas'].mean():.3f} ({r['bas'].min():.3f}-{r['bas'].max():.3f})    "
                  f"{r['shift'].mean():10.3f} {r['random'].mean():7.3f} {int((r['bas'] > r['shift']).sum()):>9d}/9 "
                  f"{r['kin_per_beat'].mean():8.2f} {ph['R']:6.3f} {ph['mean_phase_beats']:+6.3f} "
                  f"{ph['within_50ms_pct']:6.1f}% {ph['chance_pct']:5.1f}%")
        print("  phase histograms (8 bins, bin 0 centred on the beat, bin 4 on the half-beat):")
        for (src, setting), r in res.items():
            print(f"    {src:10s} {setting:9s} {r['phase']['histogram']}")
        verdict = True
        for setting in ("bailando", "prereg30"):
            print(f"\npre-registered rules, true grid, {setting}:")
            for name, ok, detail in rules(res[("true grid", setting)]):
                verdict &= ok
                print(f"  [{'pass' if ok else 'FAIL'}] {name}: {detail}")
        print(f"\nall four rules on both readings: {'PASS' if verdict else 'FAIL'}")
        print(f"bench wall time {time.time() - t0:.1f} s")
    finally:
        if not args.work:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
