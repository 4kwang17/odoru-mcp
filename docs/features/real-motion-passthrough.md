# Bring your own motion: user VMDs rendered intact, safe SMPL pickles, engine='smpl' on AIST++

Branch `finish/real-motion-passthrough`, measured against `main` at `e976abf` on 2026-12-17 (Linux, Blender 5.3.1,
MMD Tools 4.5.14, the CC0 demo mannequin). This is a bug-fix package; it claims no new capability. MMD Tools'
own VMD importer already keeps Bezier curves and IK keys (`core/vmd/importer.py`, `__setInterpolation` and the
property-animation block; [MMD-Blender/blender_mmd_tools](https://github.com/MMD-Blender/blender_mmd_tools),
3,345 stars, GPL-3.0). odoru was destroying them before MMD Tools ever saw the file. Headless VMD renderers
[YLKoKi/KomaFlow](https://github.com/YLKoKi/KomaFlow) (6 stars) and
[starryark/mmdance](https://github.com/starryark/mmdance) (7 stars) were not checked for the same defect.

## Behaviour change

`render_video` (and `render_preview`) now hand a `dance_vmd` to Blender **unchanged except for the 2 s physics
pre-roll shift** (+60 frames). Bone keys keep their position, rotation and all 64 interpolation bytes.
IK on/off and show/hide keys, morph keys, and the camera VMD's interpolation, light and self-shadow keys are
all kept.

* **Motion fix-ups are no longer applied by default** to a VMD you pass to `render_video`. `foot_grounding`
  and `clamp_limbs` run once, in `generate_dance`, on motion odoru generates or retargets.
* They still run in `render_video` if `fixups` sets `foot_grounding` or `clamp_limbs` to `true`. That path is
  **lossy**: the dance is sampled per frame (now with its Bezier curves) and reduced back to keys with linear
  handles. The original key placement and Bezier handles are lost; morph and IK/show keys are kept.
  Measured on the fixture below with `{"foot_grounding": true}`: 110 keys became 530, and the motion moved by at
  most 0.347° and 0.015 units from the source curves (the key-reduction tolerances). The fixture has no 足ＩＫ
  keys, so grounding itself changed nothing there. Grounding moves 足ＩＫ, so it has no visible effect while a
  VMD has leg IK switched off.
* Physics fix-ups (substeps, warm-up pre-roll, collider inflation) are unchanged and still on by default.
* `run_pipeline` applies motion fix-ups exactly once (`generate_dance`). It passes only the physics switches on
  to `render_video`. On main they ran twice.

## Before / after

All numbers come from `scripts/validate_real_motion.py` (no Blender; the Blender call is stubbed after
`render_video`'s prepare step). `--src` points it at another source tree. For the main baseline we used
`git archive e976abf src | tar -x -C MAIN`.

### Passthrough of a user VMD

Fixture (`validate_real_motion.py fixture OUT [--src MAIN/src]`, 1.7 s): a 4 s dance with 110 keys on 8 bones,
all with random non-linear Bezier handles, one bone first keyed at frame 17, 4 IK/show keys (leg IK off for the
first second) and 5 blink morph keys. It comes with a camera VMD of 6 keys with Bezier handles, 2 light keys and
2 self-shadow keys.

| kept in the Blender work files | main `e976abf` | this branch |
|---|---|---|
| bone keys kept exactly (name, frame + 60, pos, rot, interp) | 0 / 110 (119 linear keys written instead) | 110 / 110 |
| bone interpolation blocks kept | 0 / 110 (all rewritten to linear 20,20,107,107) | 110 / 110 |
| IK/show keys | 0 / 4 | 4 / 4 (+ a copy of the first at frame 0) |
| morph keys | 5 / 5 | 5 / 5 |
| camera interpolation blocks | 6 / 6 | 6 / 6 |
| light keys / self-shadow keys | 0 / 2, 0 / 2 | 2 / 2, 2 / 2 |
| max change of the sampled motion vs the source curves | 23.1° / 0.75 units | 0 / 0 |
| motion fix-ups sent to Blender | grounding + clamp (default) | none |

On main the 23.1° comes from the linearised curves. The same figure appears with the fix-ups switched off.
A reduced render_preview of the fixture took 10.2 s (40 % scale, 3 frames). MMD Tools imported it without error
and its log reports `IK animations: 5`.

### Hero demo (core baseline)

Commands (scratch `W`): `api.run_pipeline(..., render=False)` with the README hero arguments, then
`validate_real_motion.py prep OUT --model ... --song ... --dance W/out/dance.vmd --camera ... --lipsync ...
--start 3 --duration 12.5 [--src MAIN/src]`.

* `docs/demo/{dance,lipsync,camera}.vmd` regenerate **byte-identically** (sha256 71695c86…, 43fa2bbc…,
  990e405c…). Generated VMDs use linear handles, and `clamp_limbs` clamps 0 frames on the hero.
* Sampling rule: on the hero `dance.vmd` (2,983 keys, 24 bones, 376 frames), the Bezier-aware
  `sample_bone_tracks` matches main's linear/slerp sampler to max |Δposition| 1.1e-16 and |Δquaternion| 0.0.
  It takes 29 ms vs 14 ms.
* The Blender work-dir `dance.vmd` now equals `out/dance.vmd` shifted by +60 frames: 2,983 / 2,983 keys
  identical, and a sampled-motion difference of 0 over the song frames. On main the work file had 2,864 keys,
  2,465 kept exactly, after a second fix-up pass. That pass moved 足ＩＫ by up to 20.3° and 0.71 units, and
  lowered センター by up to 0.44 units in 144 of 376 frames. So the hero video on main showed a different motion
  from the `dance.vmd` the user received.
* 足ＩＫ feet on the rendered motion. The metric is described under the AIST++ results below. It reproduces the
  README's mannequin numbers: 0.0139 units/frame without fix-ups, 0.0069 with them.

| rendered hero motion | drift (units/frame) | p95 L / R | penetration | planted L / R |
|---|---|---|---|---|
| main (fix-ups applied twice) | 0.0055 | 0.0012 / 0.0095 | 0 | 96.0 / 95.2 % |
| this branch (once, = `docs/demo/dance.vmd`) | 0.0070 | 0.0132 / 0.0139 | 0 | 92.0 / 90.4 % |

(375 rendered frames; the 0.0069 above is over the VMD's 376 frames.)

**The "not worse" criterion is not met on mean drift: +0.0015 units/frame, about 0.1 mm per frame.**
Penetration is 0 in both. The lower figure on main came from the second pass. Every extra pass of
`foot_grounding` pulls more frames onto the floor: planted share 92 → 96 → 99.7 % and drift
0.0069 → 0.0055 → 0.0049 for 1, 2 and 3 passes at generation time (same metric). At 99.7 % the steps are
flattened, so we do not count the extra drift reduction as a quality gain.
A second generation-time pass would give main's number but change `docs/demo/dance.vmd`, so it was not
adopted.

### Final core check (heavy lock, `ODORU_BLENDER_WRAPPER` unset, run once at the end)

| | main `e976abf` (archived baseline) | this branch |
|---|---|---|
| `pytest -q` | 12 passed, 48.67 s | 20 passed (12 core + 8 new), 19.15 s (wall 19.6 s); includes the stdio MCP smoke test with a Blender render |
| hero `scripts/make_demo.py` (12.5 s shorts take over MCP stdio) | 148.7 s wall | 96.2 s wall (render_video 87.5 s); h264 1080x1920 + aac, 12.5 s |
| `docs/demo/*.vmd` | 71695c86… / 43fa2bbc… / 990e405c… | byte-identical |
| Blender work-dir `dance.vmd`, copied during the real hero render | fix-ups re-applied (see above) | 2,983 / 2,983 keys identical to `out/dance.vmd` at +60 frames, plus 48 pre-roll keys (rest at frame 0, first pose at 30, per bone); `foot_grounding`/`clamp_limbs` false in the job config |
| 足ＩＫ on the rendered motion | 0.0055 units/frame, penetration 0 | 0.0070 units/frame, penetration 0 (= `out/dance.vmd`) |

Wall times are from a shared machine and vary between runs (other branches measured 105 s for the same hero).
Frames at 2.0, 6.0 and 10.5 s of the new hero look the same as the committed `docs/demo.mp4` by eye, apart
from small hair/pose differences from the removed second fix-up pass. The re-rendered media were discarded
(`git restore docs/`).

### Rule bugs fixed (`validate_real_motion.py regressions OUT [--src MAIN/src]`, 1.9 s)

| rule | main `e976abf` | this branch | test |
|---|---|---|---|
| a bone first keyed late holds its first pose from song start (pre-roll) | ramps from rest: up to 15.3° off in song frames 0–30 | 0.0° | `test_preroll_holds_first_pose_of_late_keyed_bone` |
| `clamp_limbs` feet-gap push never slides a planted foot | both planted feet slid 0.52 units (~4 cm) | 0 | `test_clamp_does_not_slide_planted_feet` |
| a `.pkl` whose `__reduce__` calls `os.system` is refused | **executed** (marker file created) | `ValueError`, no marker | `test_smpl_pickle_rejects_code_execution` |
| `run_pipeline` applies motion fix-ups once | 2 calls | 1 call | `test_pipeline_applies_motion_fixups_once` |
| analysis/stem caches honour `ODORU_HOME` | ignored | used (default stays `~/.cache/odoru`) | `test_caches_honour_odoru_home` |
| `run_pipeline` passes `smpl_fps`/`smpl_up_axis` | no such parameters | passed | `test_run_pipeline_passes_smpl_fps` |

Also covered: `test_sampling_follows_vmd_bezier_handles`. An ease-in-out key (64,0,64,127) samples within 1e-3 of
an independent dense-curve evaluation at frames 6 and 10 of 30, and differs from linear by more than 0.05.
At the midpoint the symmetric curve equals linear. Linear handles sample exactly as before.
`test_render_keeps_bezier_and_ik_keys_of_user_vmd` covers passthrough and the explicit lossy path.

Two more details. The restricted unpickler allows only numpy `ndarray`/`dtype`/scalars and builtin
containers/scalars (protocols 0–5 tested). `.npz` loading is unchanged (`allow_pickle=False`).

The `clamp_limbs` fix is a rule change found by the AIST++ check below. On real dance the feet-gap rule fired on
103–397 frames per sequence and slid planted feet. Now only a foot in the air is pushed, ramped over 3 frames
around take-off and landing. A crossed stance on the floor is left alone and reported as
`feet_frames_crossed_on_floor`.

## engine='smpl' on real motion capture (AIST++)

The first real-data check. The data is AIST++ `motions.zip` from the v1.0 GitHub release linked on the
[download page](https://google.github.io/aistplusplus_dataset/download.html). The page labels it "Motion Data
Only (306MB)"; the file is 78.7 MB (sha256 ceff0876…) with 411 sequences. Four sequences of four genres, none in
`ignore_list.txt`, retargeted onto the CC0 mannequin. The song is a click track of the sequence's length (only
the duration matters). Command:
`validate_real_motion.py aist OUT --motions AIST/motions --ignore ignore_list.txt --seqs ...` (28 s wall).

Foot metric: the same FK metric as the framing review, which reproduces the README's 0.007. 足ＩＫ world
position comes from forward kinematics. A foot counts as planted while 足ＩＫ is within 5 % of the leg length
of its rest height. Drift is the mean horizontal displacement per frame over consecutive planted frames.
Penetration is the deepest 足ＩＫ below its rest height. Units are MMD units (1 ≈ 8 cm).

"src" is a control: the same metric on the SMPL ankle joints of the source, scaled by the root's leg-length
ratio. Each cell is drift (units/frame) / penetration (units).

| sequence (genre, length) | src | raw retarget | grounding only | clamp only, main rule | clamp only, fixed rule | default, main rule | **default, this branch** |
|---|---|---|---|---|---|---|---|
| gBR_sFM_cAll_d04_mBR0_ch01 (break, 48.0 s) | 0.059 | 0.068 / 0.449 | 0.052 / 0 | 0.094 / 0.449 | 0.068 / 0.449 | 0.080 / 0 | **0.058 / 0** |
| gJB_sFM_cAll_d07_mJB5_ch06 (ballet jazz, 29.5 s) | 0.176 | 0.198 / 0.226 | 0.177 / 0 | 0.245 / 0.226 | 0.198 / 0.226 | 0.230 / 0 | **0.179 / 0** |
| gHO_sFM_cAll_d19_mHO5_ch06 (house, 28.4 s) | 0.167 | 0.191 / 0.392 | 0.181 / 0 | 0.228 / 0.392 | 0.191 / 0.392 | 0.223 / 0 | **0.182 / 0** |
| gPO_sFM_cAll_d10_mPO1_ch02 (pop, 42.6 s) | 0.061 | 0.077 / 0.105 | 0.067 / 0 | 0.080 / 0.105 | 0.077 / 0.105 | 0.070 / 0 | **0.068 / 0** |

* No NaN in the loaded arrays or in any written VMD. `generate_dance` takes 0.9–1.8 s per sequence
  (2.9 s including the first song analysis). That is 15–22k bone keys per VMD.
* `foot_grounding` removes all floor penetration (0.105–0.449 units, up to ~3.6 cm) and lowers drift on 4/4
  sequences. Its contact detector (height + speed) finds contacts in only 1.6–46 % of frames on this fast
  dancing. It lowers センター by up to 1.26 units on ballet jazz.
* `clamp_limbs` on main raised drift on 4/4 sequences, so the default chain was worse than raw on 3/4. With the
  fixed rule the default chain is better than raw on 4/4 (−5 to −15 %).
  For the clamp-only column the improvement is **by construction**: the rule no longer moves a foot that the
  metric counts as planted. It is not independent evidence.
  The arm clamp still fires on 16–446 frames per sequence (L + R). It turns arms that hang within 12° of the
  torso outward to 12°. Whether a given model needs that was not measured; this is reported, not changed.
* `run_pipeline(engine='smpl', smpl_fps=60, render=False)` on the 2,878-frame break sequence gives
  `motion_frames` 1,439 = N/2. With `smpl_fps` unset (all main's `run_pipeline` could do) it gives 2,878: the
  dance plays at half speed and is cut after its first half (1,377 frames cut).
* By eye, at 40 % scale under the heavy lock, 4–12 s per frame: break at 47.2 s (raw and fixed), ballet jazz at
  13.9 s, pop at 14.6 s. These are the frames of the deepest raw penetration. Raw shows the front shoe cut by the
  floor; fixed shows it on the floor. Poses look natural, with no broken limbs or flipped joints.
  The frames are not committed (derived from AIST++).

Limits of this evidence:
* One model (the mannequin) and four sequences.
* The height-only "planted" test counts feet moving fast just above the floor (slides, pivots) as drift. The
  SMPL source ankles already score 0.059–0.176, so most of this "drift" is the dance itself or skate in the
  capture. Retargeting adds 0.009–0.025.
* EDGE's PFC was not computed here.

**Licence.** AIST++ annotations © Google LLC, CC BY 4.0
([facts & figures](https://google.github.io/aistplusplus_dataset/factsfigures.html)). The dataset paper is
Li, Yang, Ross, Kanazawa, "AI Choreographer: Music Conditioned 3D Dance Generation with AIST++", ICCV 2021.
The data was used for local validation only. The zip and extracted files were deleted afterwards, and nothing
derived from it is in this repository. The AIST Dance Video DB music was not used.

**Usage note.** AIST++ `.pkl` files have no fps key: pass `smpl_fps=60`. Their translation is divided by
`smpl_scaling` automatically.

## Not tested

* MikuMikuDance.exe / MikuMikuMoving playback of the VMDs odoru writes, including the new light, self-shadow and
  IK/show sections. They follow the format as MMD Tools reads it, but only MMD Tools and odoru's own reader have
  loaded them.
* A real human-authored dance VMD. None was available locally; passthrough fidelity is shown on the hand-built
  fixture only. MMD Tools turns VMD rotation curves into Bezier F-curves with component-wise quaternion
  interpolation, while MMD uses slerp. That difference was not measured.
* Real EDGE output: EDGE needs a 16 GB+ GPU; this machine has 8 GB.
* AMASS (non-commercial licence; not used).
* Windows and macOS.

## Follow-ups outside this branch's files

*Done at the merge into main: `server.py` uses `model_dump(exclude_unset=True)` for every `fixups` argument
(regression test `test_partial_fixups_object_does_not_resample_user_vmd`), `smpl_fps` / `smpl_up_axis` are on the
`run_pipeline` tool and `odoru pipeline`, and the descriptions and README were reworded.*

* `server.py` builds `fixups` with `Fixups.model_dump()`, which writes `foot_grounding=True, clamp_limbs=True`
  even when the caller set neither. Any `render_video`/`render_preview` call that passes a `fixups` object
  therefore takes the lossy path. Use `model_dump(exclude_unset=True)`.
* Expose `smpl_fps` / `smpl_up_axis` on `run_pipeline` in `server.py` and the CLI.
* Reword the `render_video` description ("applies the fix-up presets") and the README's engine='smpl' and
  clamp_limbs claims with the numbers above.
