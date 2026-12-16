# Framing fix, 직캠 fancam camera, render-free `review_take`, beat accent

Branch `alpha/framing-fancam-review`. The two "Pre-registered" sections at the end were committed on their own
(cdbff3c, 0591b92) **before** the code they judge was written or run; everything else was added afterwards.
All numbers below come from the commands next to them, run on 2026-12-17 on the CC0 demo assets (procedural
mannequin, synthetic 128 BPM song), Linux, Blender 5.3.1 (snap), MMD Tools as fetched by `odoru setup`.

| Claim | Status | Evidence |
|---|---|---|
| Full-body shots keep head-top + both toes in frame in >= 95 % of frames | holds on the demo: 171/171 shots at 100 % (was 0/171 passing, 28.2 % of frames) | `scripts/bench_framing.py` |
| The camera eye stays >= 0.1 model heights above the floor | holds: 100 % of 22,734 frames, lowest 0.114 H | same |
| Medium shots keep raised hands in frame (>= 90 %) | holds: 27/27 medium shots, every raised hand 100 % | same |
| fancam: 0 cuts, whole body in frame >= 98 %, deterministic, <= 12 deg/s | holds: 0 cuts, 100 %, byte-identical, max 1.86 deg/s | same |
| fancam beats the 正面固定 front-fixed camera | only for the hands in 9:16 (100 % vs 92-94 %); head + toes are 100 % for both | same |
| `review_take`: JSON + one image, <= 3 s, flags main's camera, passes the new one | holds: 1.30 s with an uncached song analysis (0.18 s cached) | below |
| The dance's motion pauses land on the beat (pre-registered rules 1-4) | **failed** before the change (2/9 runs); **passes** after the one pre-registered beat-accent warp (9/9 runs), on one synthetic song | `scripts/bench_beats.py` |

![main vs fixed low_hero shot at 7.0 s](framing-fancam-review/low_hero_7s_before_after.jpg)

*Left: main e976abf's camera at 7.0 s of the hero take (low_hero shot): the legs are cut at the shins. Right: this
branch. Blender renders at 40 % scale; the crosses are `review.project()`'s predictions for head-top, hips, knees
and toes, drawn on top of the render (green/cyan at the bottom = toes).*

## The bugs, stated precisely

1. **main: full-body shots did not frame the feet.** `camera.make_camera` placed the camera at a fixed distance
   from a blend of 頭 and 上半身 and never checked the feet. On the hero take (`docs/demo/camera.vmd` of main) the
   wide shot has the toes in frame in 60.4 % / 51.4 % of frames (left/right) and the low_hero shot in 0 %. Over the
   bench grid every one of the 171 full-body shots failed (wide 51.9 %, full 0.0 %, low_hero 0.0 %, high 43.3 % of
   frames with head-top and both toes in frame). Main's camera never went under the floor (lowest eye 0.20 H).
2. **Introduced by the interrupted first version of this branch: the low-angle camera went under the stage.**
   Backing a -14 deg camera off along its view axis to fit the feet lowers it. The archived render
   `val_new/pv_t007.00.png` (00:54, before `FLOOR_CLEARANCE` existed) shows the stage from below: the feet were inside
   the frustum but hidden by the floor. The fix tilts the shot up in 2 deg steps until the eye is >= 0.1 model heights
   above the floor (the hero's low_hero ends at -10 deg). Regression test:
   `test_low_angle_camera_stays_above_the_floor` (without the clearance the same shot is under the floor in 100 % of
   frames with toes 0 %; checked by setting `FLOOR_CLEARANCE` to -1e9).
3. **main: a take that starts mid-bar cut off the beat.** Shot lengths were counted in bars from t = 0 of the take,
   so the hero (which starts 3.0 s into the song) cut at 3.700 s, 100.9 ms after a tracked beat. The end of a shot is
   now snapped to the nearest downbeat within half a bar. Regression test:
   `test_first_cut_lands_on_a_downbeat_when_take_starts_mid_bar` (fails on main's `plan_shots`: starts 4.0, 8.0, ...
   against downbeats at 4.75, 8.75, ...). On the hero this merges main's 0.8 s medium shot into the opening wide shot.
4. **main: `_vocal_activity_from_vmd` read only hiragana vowel morphs** (`set("あいうえお")`), while `make_lipsync`
   writes ア/a/A-style names on models that lack あ. It now uses `lipsync.MORPH_CANDIDATES`. Regression test:
   `test_vocal_activity_reads_katakana_and_latin_vowel_morphs`.
5. Two rule bugs in the unfinished `review_take`, found while verifying it, fixed with regression tests:
   the cut rule judged cuts against downbeats only, so the planner's designed pull-out half a bar after a drop
   (beat 3) was reported as an issue (`test_cut_on_beat_three_after_a_drop_is_not_flagged`); the mouth rule counted
   one-frame gaps between sung notes as "mouth open during the instrumental": all 23 such frames of the hero
   (13.3 %) were single frames next to singing (`test_mouth_check_ignores_one_frame_gaps_between_notes`).

## What changed

* `src/odoru/camera.py`: per-shot promises (`SHOT_PROMISES`), an exact per-frame solver (`solve_framing`: for a fixed
  camera orientation the frustum constraints are linear in the camera position, so the closest feasible camera and
  the feasible window for the frame centre are closed-form), the floor clearance, the mid-bar cut fix, `make_fancam`,
  and `camera_basis`/`project` (the MMD Tools camera convention). Docstring now says "tested in MMD Tools for Blender
  only" instead of "works in MMD/MMM/mmd_tools".
* `src/odoru/api.py`: `_dance_track` passes FK body points to the camera; `make_camera_vmd(style="fancam")`; every
  returned shot carries `in_frame_pct` measured on the written VMD, and `cuts` is now the number of cuts (it was the
  number of shots); the vocal-morph fix.
* `src/odoru/review.py`, `src/odoru/tools_review.py`: `review_take` (library function and MCP tool module).
* `src/odoru/dance/procedural.py`: `accent_beats` (the beat-accent warp, strength 0.75), applied in `generate`.
* `scripts/bench_framing.py`, `scripts/bench_beats.py`, `tests/test_camera_review.py` (11 tests).

## Results

### Framing (`uv run python scripts/bench_framing.py`, 18.7 s wall)

Grid: hero segment (3.0 s + 12.5 s) and full song (15.5 s) x styles cute/cool/energetic x seeds 0/1/2 x aspects
9:16/16:9/1:1, the same shot plan rendered with main's framing ("before": a Track without body points, which writes
the same bytes as main's `make_camera` for the same plan, checked) and with the solver ("after"). Each camera is
written as VMD, read back, sampled per frame and projected.

| shots | before: frames with all promised points in frame | shots < threshold | after | shots < threshold |
|---|---|---|---|---|
| wide/full/low_hero/high (171) | 28.2 % (min 0.0 %); 28.9 % re-run on the shipped dance | 171 | 100.0 % (min 100.0 %) | 0 |
| medium (27) | 98.6 % (min 81.2 %) | 1 | 100.0 % | 0 |
| close (72) | 100.0 % | 0 | 100.0 % | 0 |

* Camera eye >= 0.1 H above the floor: 100.00 % of 22,734 frames after (lowest 0.115 H; 0.114 H after the dance change).
* Shot sizes (median frame height in body heights at the hips) are unchanged except low_hero 0.98 -> 1.06: the solver
  re-centres the frame on head-top..toes instead of zooming out.
* The two acceptance configurations (hero segment): cute/seed 0/9:16 has wide 51.5 % -> 100 %, low_hero 0 % -> 100 %;
  energetic/seed 1/16:9 has wide 53.7 % -> 100 %, low_hero 0 % -> 100 %, high 39.4 % -> 100 %; close shots 100 %
  in both; eye >= 0.1 H in every frame (lowest 0.12 H, in low_hero). Neither has a medium shot, so the medium rule is
  judged on the bench's 27 medium shots (raised hands: three of 36 hand/shot pairs were below 90 % before, 60-65 %;
  all 100 % after).
* Re-run after the beat-accent commit (the camera follows the dance): identical verdicts (171/171, 27/27, 72/72).

**Projection check.** `review.project()` was checked against Blender renders, not only against itself: the overlays
above (re-rendered for this report at 7.0 s, 432x768, 6.3 s and 10.9 s per render) put the predicted head-top, hips,
knees and toes on the rendered model; for main's camera the toes are predicted at y = 942/954 px, below the 768 px
frame, and the render shows the legs cut at the shins. The archived overlays `val_new` and `val_fan` (00:54/00:58)
agree as well, but camera.py changed after them, so this report relies on the new render.

### fancam (직캠 take)

One uncut shot from the audience's eye line, tilted up 1-5 deg, with seeded handheld drift (yaw/pitch/roll, angular speed
capped at 12 deg/s), pushing in while the music is loud and pulling out while it is quiet, following the dancer by
translating with her smoothed centre. Promise: head-top, both toes and both hand tips, >= 98 %.

| | 9:16 | 16:9 | 1:1 |
|---|---|---|---|
| fancam: cuts / whole body in frame (mean, min) | 0 / 100.0 %, 100.0 % | 0 / 100.0 %, 100.0 % | 0 / 100.0 %, 100.0 % |
| 正面固定 baseline: whole body (mean, min) | 94.2 %, 85.4 % | 100.0 %, 100.0 % | 100.0 %, 100.0 % |
| head-top + both toes, min over takes (both) | 100 % | 100 % | 100 % |
| frame height in body heights: fancam / baseline | 1.61 / 1.28 | 1.35 / 1.28 | 1.35 / 1.28 |

18 takes per aspect (the bench grid). Max angular speed 1.86 deg/s (the cap is a guard; the drift never reaches it);
re-running the same seed gives byte-identical camera.vmd (all 54 takes); 0.03 s per take. The 正面固定 baseline is
vmd-camera-generator's front-fixed mode re-implemented from its source (`src/lib/camera.ts`,
`generateFixedFrontMotion`, MIT): look-at = センター+全ての親+グルーブ positions, height max(eye x 0.7, 8), distance
45, fov 30, a key every 15 frames. After the dance change its 9:16 whole-body score is 92.2 % (min 80.6 %).

Honest reading: on this ~19-unit mannequin a fixed camera 45 units away already keeps head and feet in frame; the
fancam's measured advantage is the hands in portrait framing, at the cost of a smaller dancer in 9:16. It also scales
with the model's height (the baseline's 45 units is fixed), which was not tested on other models.

Hero fancam through the API (`api.make_camera_vmd(..., style="fancam")`, warped dance): 0 cuts, 188 keys, every
promised point 100 %, eye at least 4.65 units above the floor, 0.05 s. Rendered at 40 % scale in 31.9 s:

![fancam take of the hero segment](framing-fancam-review/fancam_9x16.gif)

### `review_take` on the 12.5 s hero take

| | main's camera.vmd + main's shot list | this branch's camera.vmd |
|---|---|---|
| wide | 51.4 % (toes 60.4 / 51.4 %) - fail | 100 % |
| low_hero | 0.0 % (toes 0 / 0 %) - fail | 100 % (eye >= 2.28 units = 0.12 H) |
| medium / close | 92.0 % / 100 % | - / 100 % |
| cuts vs nearest tracked beat | +100.9, +5.4, -13.2, +10.5 ms - fail | +5.4, -13.2, +10.5 ms |
| cuts vs the true 128 BPM grid (info) | +137.5, +33.3, +29.2, +50.0 ms | +33.3, +29.2, +50.0 ms |
| verdict camera / feet / mouth | **false** / true / true | true / true / true |

Storyboards (one PNG per call): [main](framing-fancam-review/review_take_main_camera.png),
[this branch](framing-fancam-review/review_take_new_camera.png).

* Wall time: 1.30 s with an uncached song analysis, 0.18 s cached, plus 0.6 s of Python imports (CPU, no Blender).
* Cuts against the true grid are 29-50 ms late: the tracked beats lag the grid by a median 32.2 ms on this segment
  (mean 27.8, n = 26) and cuts are rounded to whole frames (up to 17 ms). They are reported, not flagged.
* Feet (height-only contact: 足ＩＫ within 5 % of the leg length of its rest height): skate 0.0069 units/frame
  (L 0.0050, R 0.0089; p95 0.013-0.014), no floor penetration, on main's dance. This matches the README's
  0.007 units/frame; that figure comes from the foot_grounding fix-up's own contact detector (height + speed), so
  the two agree in value but not exactly in definition. With the beat-accent dance: 0.0062 mean, p95 0.017.
* Mouth (clean demo stem): open in 100 % of sung frames and 0.0 % of instrumental frames with the one-frame guard.
* EDGE's PFC is reported (0.026 in EDGE's x 10^4 units, on the MMD feet) but is not comparable to EDGE's AIST++ table
  (ground truth 1.332): the
  procedural feet are pinned by construction, so foot speed while the root accelerates is near zero.

### Beat bench (`uv run python scripts/bench_beats.py`, 1.6 s wall)

Bailando's Beat Align Score ([paper](https://arxiv.org/abs/2203.13055) Eq. 15, Table 1;
[code](https://github.com/lisiyao21/Bailando/blob/main/utils/beat_align_score.py)): motion beats = strict local minima
of the mean joint speed after `gaussian_filter(sigma=5)` at 60 fps; BAS = mean over music beats of
exp(-d^2 / (2 x 9)), d in 60 fps frames (sigma 3 frames = 50 ms). 24 SMPL joints of the procedural motion before
retargeting; hero segment; 3 styles x 3 seeds; random control = 200 draws from one Generator seeded 0.

Main's dance (reproduces the reconciler's `bas_check.py` to the third decimal):

| beats | setting | odoru BAS | half-shift | random | odoru > shift | R / mean phase | within 50 ms (chance) |
|---|---|---|---|---|---|---|---|
| tracked | Bailando 60 fps, 5, 3 | 0.185 | 0.443 | 0.166 | 2/9 | 0.405 / +0.472 | 27.9 % (21.5 %) |
| true grid | Bailando 60 fps, 5, 3 | 0.168 | 0.402 | 0.162 | 2/9 | 0.414 / -0.447 | 25.5 % (21.3 %) |
| true grid | 30 fps, 2.5, 1.5 | 0.162 | 0.430 | 0.160 | 2/9 | 0.442 / -0.472 | 23.6 % (21.3 %) |
| tracked | light 30 fps, 1, 1.5 | 0.562 | 0.482 | 0.277 | 6/9 | 0.046 / -0.025 | 47.0 % (21.5 %) |
| true grid | light 30 fps, 1, 1.5 | 0.569 | 0.508 | 0.275 | 6/9 | 0.035 / -0.058 | 46.1 % (21.3 %) |

Under Bailando's settings the pauses of main's dance sit on the **half-beat** (mean phase about +-0.45 beat): it fails
all four pre-registered rules. Under light smoothing it wins 6/9 runs, which still fails rule 1.

**The one beat-accent attempt** (pre-registered in 0591b92): `b -> b - s sin(2 pi b) / (2 pi)`. Strength by the jerk
guard alone (`--select-strength`): mean SMPL-joint jerk 157.6 m/s^3 unwarped; s = 1.0: 1.719 x (over the 1.5 x
limit), **s = 0.75: 1.323 x**, 0.5: 1.024 x, 0.25: 0.895 x. One BAS run at s = 0.75 (`--candidate-accent 0.75`, now
the shipped default):

| beats | setting | odoru BAS | half-shift | random | odoru > shift | R / mean phase | within 50 ms (chance) |
|---|---|---|---|---|---|---|---|
| tracked | Bailando 60 fps, 5, 3 | 0.759 | 0.166 | 0.222 | 9/9 | 0.623 / -0.020 | 80.1 % (21.5 %) |
| true grid | Bailando 60 fps, 5, 3 | 0.666 | 0.154 | 0.218 | 9/9 | 0.602 / +0.041 | 76.2 % (21.3 %) |
| true grid | 30 fps, 2.5, 1.5 | 0.708 | 0.157 | 0.217 | 9/9 | 0.599 / +0.013 | 76.2 % (21.3 %) |
| true grid | light 30 fps, 1, 1.5 | 0.728 | 0.428 | 0.290 | 9/9 | 0.257 / +0.029 | 56.9 % (21.3 %) |

Rules on the true grid, both readings: (1) +0.512 / +0.551 over the shift in 9/9 runs; (2) 0.666 / 0.708 vs random +
0.15 = 0.368 / 0.367; (3) R 0.602 / 0.599 with mean phase +0.041 / +0.013 beat; (4) 76.2 % vs 2 x 21.3 %. The three
pre-registered preview frames (2.0, 6.0 and 10.0 s of the hero take, 40 % scale) showed no broken pose, no foot off
the floor and no limb through the body. **Kept** (commit 8b12808), with
`test_kinematic_beats_land_on_music_beats`. `bench_beats.py --candidate-accent 0` still reproduces main's numbers.

How to read this, critically:

* It is not new. Retiming motion so its beats meet the music's is old: Kim, Park & Shin, "Rhythmic-motion synthesis
  based on motion-beat analysis", ACM TOG 22(3), SIGGRAPH 2003; Shiratori, Nakazawa & Ikeuchi, "Dancing-to-Music
  Character Animation", Computer Graphics Forum 25(3), Eurographics 2006. This is a one-line instance of it.
* It optimises the construct the metric measures. A BAS of 0.67 is far above the AIST++ ground truth (0.2374 in
  Bailando's Table 1, where Bailando scores 0.2332 and FACT 0.2209; 0.24 in EDGE's Table 1, EDGE 0.26). EDGE
  (Tseng et al., CVPR 2023, Sec. 5) argues exactly this: generated dances can beat real ones on BAS, and a valid
  half-time dance scores badly. So the result says the motion's pauses now land on the beat, which was the failing
  claim; it says nothing about whether the dance looks better. No human rating was done.
* Costs: jerk +32 %; mid-beat motion runs 1.75 x faster; foot skate p95 0.014 -> 0.017 units/frame.
* Evidence base: one synthetic 128 BPM 4/4 song, one 12.5 s segment, 9 runs. Real songs (tempo drift, swing,
  rubato) are untested; the tracked-beat lag (below) is still there and the rules pass on the true grid anyway.

README wording this supports: "moves are planned in bars and eased into every beat; on the demo song the motion's
pauses land on the beat (Bailando BAS 0.67 vs 0.15 for a half-beat-shifted copy, 9/9 runs)". Not supported:
"never breaks" (never measured), or any claim about real songs or about dance quality.

### Beat latency (measured by the reconciler with `latency.py`; `audio.py` untouched)

Tracked beats lag known onsets: kick clicks 23.4 / 26.1 / 23.7 ms (96/128/150 BPM), broadband ticks
15.7 / 16.0 / 14.7 ms, the demo song median 34.9 ms (mean 35.9, max 69.7, n = 33); 32.2 ms median on the hero segment
here. The pre-registered correction rule needs > 20 ms on all fixtures and the tick fixtures fail it, so `audio.py`
stays as it is. The critic's 390 ms outlier did not reproduce. There is a systematic 15-36 ms positive lag.

### Core baseline, before and after

| | main e976abf (archived baseline) | this branch (end of work, under the shared heavy-job lock) |
|---|---|---|
| `uv run pytest` | 12 passed, 48.67 s | 23 passed (12 core + 11 new), 18.40 s; `test_camera_cuts_on_the_drop` and `test_procedural_groove_dips_on_the_beat` unchanged and passing |
| hero (`scripts/make_demo.py`, run_pipeline over MCP stdio) | 148.7 s | 105.2 s; h264 1080x1920 + aac, 12.5 s |
| lipsync.vmd sha256 | 43fa2bbc... | 43fa2bbc... (identical) |
| dance.vmd sha256 | 71695c86... | 379cfd28... (changed by the beat accent, commit 8b12808; identical through the framing commit 1bd2dbc) |
| camera.vmd sha256 | 990e405c... | 9591269c... (changed on purpose) |

Wall times depend on what else the shared machine was doing; they are not a speed claim. The hero frames at 6.0 s and
7.5 s, which cut the legs on main, now show the whole body down to the feet on the stage. `docs/demo/` was restored
afterwards (the integrator regenerates it).

## Prior art (stars via `gh api` on 2026-12-17)

| What | Where | Relation |
|---|---|---|
| Group framing ("keep these targets in frame") | Cinemachine, [Unity-Technologies/com.unity.cinemachine](https://github.com/Unity-Technologies/com.unity.cinemachine), 726 stars | the same idea; the solver here is a closed-form special case |
| Through-the-lens camera control | Gleicher & Witkin, SIGGRAPH 1992 | image-space constraints on a camera |
| Toric-space framing | Lino & Christie, "Intuitive and efficient camera control with the toric space", ACM TOG 34(4), 2015 | exact framing of two targets |
| Beat-cut MMD camera from audio, incl. 正面固定 | [taka23asuka/vmd-camera-generator](https://github.com/taka23asuka/vmd-camera-generator), 4 stars, MIT, created 2026-10-28 | the fancam's baseline (re-implemented in the bench) |
| Learned MMD dance camera; bone visibility and Dancer Missing Rate | [Carmenw1203/DanceCamera3D-Official](https://github.com/Carmenw1203/DanceCamera3D-Official), 119 stars, MIT | `review_take` reuses its metric definitions |
| BAS | [lisiyao21/Bailando](https://github.com/lisiyao21/Bailando), 444 stars | metric definition |
| PFC, BAS critique | [Stanford-TML/EDGE](https://github.com/Stanford-TML/EDGE), 592 stars, MIT | metric definition and critique |
| MMD camera import convention | [MMD-Blender/blender_mmd_tools](https://github.com/MMD-Blender/blender_mmd_tools), 3,345 stars, GPL-3.0 | `camera_basis` matches its import (fetched at runtime, not vendored) |

`review_take` claim, limited to what was searched: GitHub repository searches for "vmd camera", "mmd camera
generator", "camera vmd generator", "mmd framing", "vmd analyzer", "dance camera metrics", "vrm camera framing",
"mmd auto camera", "MikuMikuDance camera", "vmd checker", "mmd camera motion", "auto camera dance" and "vmd motion
analysis" found no MMD or VRM tool that returns per-shot framing, foot-contact and beat metrics as JSON without
rendering. DanceCamera3D's evaluation scripts compute camera metrics on its own dataset; they are research scripts,
not a tool for a user's PMX + VMD files (not verified beyond reading them).

## Limits

* Camera interpolation: odoru writes keys every 2-4 frames with linear handles, and `review_take` samples the VMD's
  Bezier curves; MMD Tools was the only consumer tested. MikuMikuDance, MikuMikuMoving and web players were not run.
* One dancer. The promises use FK of the dance on the model's own skeleton; feet use the IK targets, knees and other
  IK-driven joints use stored FK rotations and are approximate. Mesh extents (skirts, hair, props) are not promised:
  head-top is the top of the mesh in the rest pose, hand tips are estimated from the finger bones.
* Raised hands are promised only in medium shots and the fancam; full-body shots may crop raised hands (visible in
  the low_hero image above).
* Only the procedural mannequin and the synthetic demo song were measured. Learned or captured motion, other model
  sizes and real songs are untested.
* The `review_take` thresholds (95/90/98 %, 50 ms, 10 % mouth) are rules of thumb, not perceptual measurements.

## Integration notes (files this branch does not own)

*Done at the merge into main: `review_take` is registered by `server.py`, `fancam` is in the `make_camera_vmd` /
`run_pipeline` Literals and the CLI, the README uses the wording below, and `docs/demo/` was regenerated (dance
`379cfd28…`, camera `9591269c…`, lipsync `43fa2bbc…`, as predicted here). `review._bezier_y_at_x` was replaced by
`vmd.bezier_ease`.*

* `server.py`: register the tool with `from . import tools_review` and `tools_review.register(mcp, jobs)`; add
  `"fancam"` to `make_camera_vmd`'s `style` and `run_pipeline`'s `camera_style` Literals. `cli.py`: add `fancam` to
  `camera --style` choices.
* README: replace "beat-synced" / "on the beat and never breaks" with the wording above; "load them in
  MikuMikuDance/MikuMikuMoving, mmd_tools, or any web player" with "tested in MMD Tools for Blender"; mention
  `review_take` and the fancam with the numbers above.
* Regenerate `docs/demo/` (dance.vmd changes with the beat accent, camera.vmd with the solver).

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
