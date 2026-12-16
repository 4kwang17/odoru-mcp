# Framing fix, 직캠 fancam camera, render-free `review_take`

Status: work in progress on branch `alpha/framing-fancam-review`. This file is written in two passes. The section
"Pre-registered thresholds" below was committed on its own, **before** `scripts/bench_beats.py` existed or was
run. Results are added in later commits.

## Pre-registered thresholds (written before running the beat bench)

### Disclosure: what had already been seen

Before writing these thresholds I ran exploratory one-off scripts while trying to reproduce the critic's baseline
(BAS 0.646 for odoru vs 0.549 for the half-beat-shifted copy vs 0.329 for random beats; 1.49 kinematic beats per
music beat; tracked beats, sigma 1.5 frames at 30 fps). Those runs had already shown the following:

* With Bailando's smoothing (`gaussian_filter(kinetic_vel, 5)` at 60 fps, i.e. 2.5 frames at 30 fps), odoru's
  kinematic beats fall mostly near the half-beat. On SMPL joints for the 12.5 s hero segment, 3 styles × 3 seeds,
  tracked beats: BAS 0.161 vs 0.393 for the half-shifted copy vs 0.156 for random beats.
* With 1-frame smoothing at 30 fps on the full 15.5 s song, the numbers are close to the critic's: 0.639 vs 0.535
  vs 0.304, with 1.44 kinematic beats per music beat.

So the thresholds below were not set blind to the direction of the result. They were set from first principles
(what a reader means by "on the beat") and were not tuned afterwards. The bench reports both smoothing settings.

### Definitions

* **BAS** follows Bailando's definition and code
  ([paper](https://arxiv.org/abs/2203.13055), CVPR 2022;
  [utils/beat_align_score.py](https://github.com/lisiyao21/Bailando/blob/main/utils/beat_align_score.py)):
  * motion beats are the strict local minima (`argrelextrema(np.less)`) of the mean per-joint speed after
    `gaussian_filter(·, 5)` at 60 fps;
  * BAS is the mean over music beats of `exp(-min_d² / (2·9))` at 60 fps, i.e. σ = 3 frames = 50 ms.
  * odoru runs at 30 fps, so both sigmas are halved: smoothing 2.5 frames and σ 1.5 frames. Joints are the 24
    SMPL-layout joints of the procedural motion before retargeting.
  * This is the **primary** definition. The critic-like variant (smoothing σ = 1 frame at 30 fps) is reported as a
    sensitivity check only and cannot by itself justify the wording.
* **Controls**, always shown next to odoru's score:
  * the same motion beats shifted by half a beat period;
  * random motion beats with the same count, uniform over the clip, mean of 200 draws.
* **Beat sources**: odoru's tracked beats (`analysis["beats"]`) and the demo song's exact grid
  (`demo_assets.BPM` = 128, bar 1 at t = 0 s of the song).
* **Phase statistics** over all kinematic beats:
  * the phase inside the music beat that contains the kinematic beat;
  * an 8-bin histogram whose bin 0 is centred on the beat;
  * the first-harmonic vector strength R and mean phase;
  * the share of kinematic beats within ±50 ms of a music beat. Chance level is 100 ms / beat period, which is 21.3 %
    at 128 BPM.

### Wording rule (true 128 BPM grid, primary definition, 3 styles × 3 seeds on the demo song)

The README may say the dance is **"on the beat"** or **"beat-synced"** only if all four of these hold:

1. **Separates from the half-beat-shifted copy.** Mean BAS(odoru) − BAS(shifted) ≥ +0.10, and odoru is higher in
   at least 8 of the 9 runs.
2. **Beats random beats.** Mean BAS(odoru) ≥ mean BAS(random) + 0.15.
3. **Phase concentrates on the beat.** R ≥ 0.30 with the mean phase within ±0.125 beat of 0.
4. **±50 ms share** is at least 2 × chance.

Outcomes:

* If rule 1 fails, the docs say that odoru's motion does not separate from a half-beat-shifted copy under
  Bailando's BAS, and recommend softening the README's "beat-synced" / "on the beat". A suggested wording is
  "beat-timed: moves are authored on beat phase and planned in bars".
* If rule 1 holds but rule 3 or 4 fails, the wording becomes "moves are timed to the beat grid, but the motion's
  pauses are not concentrated on the beat".

### Beat-latency rule (given in the task, restated before measuring)

1. Re-measure the tracked-beat lag on at least 3 synthetic click fixtures with known onsets.
2. If the median lag is > 20 ms on **all** of them:
   * correct `audio.analyze`, using one calibrated constant or onset backtracking;
   * bump the analysis cache version;
   * add `test_beats_not_late_on_click_track`, which requires median |error| ≤ 12 ms at 3 BPMs and no beat off
     by more than half a beat;
   * regenerate `docs/demo/dance.vmd` and `camera.vmd` in a separate commit;
   * report BAS against the true grid before and after.
3. Otherwise leave `audio.py` untouched and document why.

## Pre-registered: one beat-accent attempt (written before it was coded or run)

Written after the four rules above and after seeing only the baseline (unchanged dance) numbers listed in the
disclosure and the reconciler's reproduction (Bailando settings, true grid: odoru 0.168 vs half-shift 0.402 vs
random 0.162, 2/9 runs above the shift). One more baseline observation before writing this: on the hero take, the
MMD-space motion (after retargeting and fix-ups, 30 fps, smoothing 2.5 frames) has its kinematic beats concentrated
on the half-beat (vector strength R = 0.81, histogram peak in the bin centred on phase 0.5).

**The change (exactly one attempt).** A time warp of the beat index that drives every procedural move:

    b_warped = b - s * sin(2*pi*b) / (2*pi)

The phase speed becomes `1 - s*cos(2*pi*b)`: `(1 - s)` on each beat, `(1 + s)` on each half-beat. Integer and
half-integer beats map to themselves, so move boundaries and every authored accent stay where they are; motion
eases into each beat and out of it. It is monotonic for `s <= 1`.

**Strength, chosen before any BAS run, by the naturalness guard alone.** `s` is the largest value in
{1.0, 0.75, 0.5, 0.25} whose mean SMPL-joint jerk is at most 1.5 x the baseline's. Jerk is the third finite
difference of the 24 SMPL joint positions (metres) times fps^3, at 30 fps, averaged over joints, frames and the 9 runs
(hero segment 3.0 s + 12.5 s, styles cute/cool/energetic, seeds 0/1/2). `scripts/bench_beats.py --select-strength`
prints only the jerk ratios. If no value passes, the change is dropped without a BAS run. This is a dose-finding
step on the side-effect measure only, like a phase I trial before the efficacy test; BAS is computed once, for the
selected `s`.

**Keep rule.** The change stays only if all of these hold for the selected `s`:

1. the jerk guard above (mean jerk <= 1.5 x baseline);
2. rules 1-4 above on the true 128 BPM grid, under **both** readings of Bailando's definition:
   (a) motion generated at 60 fps with Bailando's exact constants (smoothing sigma 5 frames, BAS sigma 3 frames), as
   the reconciler ran it, and (b) the literal reading written above (30 fps, smoothing 2.5 frames, sigma 1.5 frames);
3. three preview frames of the warped hero dance (Blender, <= 40 % scale), inspected by eye, show no visible artefact
   (pops, foot sliding, limbs through the body). This render happens only if 1 and 2 pass.

If any fails, `src/odoru/dance/procedural.py` is reverted and the README must say "beat-timed moves planned in bars",
not "on the beat" or "beat-synced".
