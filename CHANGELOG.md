# Changelog

All numbers were measured on the CC0 demo mannequin and the synthetic 128 BPM demo song on one Linux machine
(Blender 5.3.1 snap or the portable 4.5.18, RTX 5070 shared with other jobs), unless a line says otherwise. The
commands and full tables are in [docs/features/](docs/features/).

## Unreleased

### Works first try ([details](docs/features/first-try-reliability.md))

- Every tool returns the cause plus a `Fix:` line. Before, the MCP SDK reduced any error to
  `Error executing tool <name>`: 0/5 probed bad-input calls were readable, now 5/5.
- Bad inputs fail in the same call before any work starts. `run_pipeline` with a missing song: before, a job
  started and `out_dir` was created; now `isError` in 0.001 s and nothing is created.
- Blender older than 4.2 (Ubuntu's apt 3.0.1/4.0.2) is refused by name. A Blender that fails to run is reported as
  not running instead of "unparseable version".
- `odoru setup --download-blender` and the `download_blender` tool (Linux x64): the official Blender 4.5.18 LTS,
  sha256-pinned. On a simulated fresh account: setup 45.6 s, then a 4 s draft render in 33.6 s.
- New: `odoru doctor` (checks + MCP configs with absolute paths), `make_demo_assets` tool, `try_odoru` prompt,
  `render_preview(engine=...)`, more `odoru pipeline` flags. Failed jobs show `error` and `hint`.

### Bring your own motion ([details](docs/features/real-motion-passthrough.md))

- **Behaviour change:** a dance VMD you pass to `render_video` reaches Blender unchanged apart from the 2 s
  physics pre-roll. On a hand-built fixture: bone keys with Bezier handles kept 0/110 before, 110/110 now; IK/show
  keys 0/4 → 4/4; light/self-shadow keys 0/2 → 2/2. Motion fix-ups no longer run on it unless `fixups` asks for
  them (that path resamples and is lossy).
- `run_pipeline` applies the motion fix-ups once instead of twice. The rendered hero now shows the same motion as
  the `dance.vmd` you get. Before, the second pass changed it by up to 20.3°.
- `.pkl` motion files load through a restricted unpickler. A pickle that runs `os.system` executed before and is
  refused now.
- `run_pipeline` / `odoru pipeline` accept `smpl_fps` and `smpl_up_axis`. AIST++ files (60 fps, no fps key)
  played at half speed before.
- `engine="smpl"` checked on real motion capture for the first time: 4 AIST++ sequences, floor penetration
  0.105-0.449 units → 0, planted-foot drift 5-15 % lower than raw.
- Song-analysis and vocal-stem caches honour `ODORU_HOME`.
- Rule bugs fixed, each with a regression test: the pre-roll ramped a late-keyed bone from the rest pose (up to
  15.3° off); `clamp_limbs` slid planted feet sideways by up to 0.52 units.
- Not met: foot drift on the rendered hero is 0.0070 units/frame vs 0.0055 before, because before the grounding ran
  twice.

### Framing, fancam, review ([details](docs/features/framing-fancam-review.md))

- Full-body shots keep head-top and both toes in frame: 171/171 bench shots at 100 % (before: 0/171 passing,
  28.9 % of frames on the shipped dance; 28.2 % before the beat-accent change). The camera stays ≥ 0.1 model heights above the floor in 100 % of 22,734 frames.
- `camera_style="fancam"`: one uncut take, whole body in frame in 100 % of 54 bench takes, byte-identical per
  seed.
- `review_take` tool and `odoru review`: render-free QA as JSON plus one storyboard PNG, 1-2 s.
- A take that starts mid-bar no longer cuts 100.9 ms off the beat.
- `make_camera_vmd` reports `cuts` as the number of cuts (it was the number of shots) and each shot's measured
  in-frame %.
- Vocal activity reads ア/a/A-style vowel morphs, not only あいうえお.
- Dance: motion is eased into every beat (pre-registered single attempt). Bailando BAS on the true grid: 0.168 →
  0.666, vs 0.154 for a half-beat-shifted copy; odoru beats the shifted copy in 9/9 runs (2/9 before). Jerk
  +32 %. One synthetic song; no human rating.

### Integration

- `review_take` is served by the main server. `fancam` is available in `make_camera_vmd`, `run_pipeline`,
  `odoru camera` and `odoru pipeline`. `smpl_fps`/`smpl_up_axis` are exposed on `run_pipeline`.
- `fixups` objects passed to `render_video`, `render_preview`, `generate_dance` or `run_pipeline` now send only the
  switches the caller set. Before, every unset switch was sent as `true`, which made `render_video` resample a user
  VMD whenever any `fixups` object was passed.
- One Bezier evaluator (`vmd.bezier_ease`) serves the VMD sampler and `review_take`.
- README rewritten around measured claims. It drops "loads in MikuMikuDance/MikuMikuMoving/any web player",
  "runs on any OS" and "on the beat and never breaks", and adds the lip-sync accuracy vs pitch (8/10 at 196 Hz,
  6/10 at 262 Hz, 2/10 at 392 Hz on the matched synthetic voice).
- Demo regenerated: both takes side by side (`scripts/make_demo.py`). New: `docs/social-preview.png`, CI,
  issue templates, CONTRIBUTING.
- `docs/fixups.png`: the substeps pair was dropped (no visible difference); the colliders pair is captioned as
  standing, not "during a kick".

- Independent re-check before launch (fresh clone, cold uv cache, empty `ODORU_HOME`) fixed four things:
  - `review_take`'s own errors (a `.wav` as `model_path`, a dance VMD as `camera_vmd`, a file that is not a VMD)
    came back without a `Fix:` line, and the CLI called them "probably an odoru bug". They now carry a fix like
    every other tool. Regression test: `test_review_take_errors_carry_fix_line`.
  - `odoru doctor` counted cached song analyses in `~/.cache/odoru` instead of `$ODORU_HOME`. Regression test:
    `test_doctor_counts_analyses_in_odoru_home`.
  - The storyboard labelled inferred full-body shots `#1 FULL BOD` (cut to the panel width); now `#1 FULL`.
  - Demo GIF: each half is labelled, and the loop starts at the MV take's punch-in on the drop, so the first frame
    already shows the two cameras differ. Re-composed from a fresh render with byte-identical VMDs
    (`scripts/make_demo.py --compose-only`).
- README: comparison rows for mmd-mcp (it writes keys and exports AVI through MMD.exe) and mmdance (it retargets
  existing VMDs onto Mixamo rigs) corrected; framing numbers re-measured on the shipped dance (28.9 %, 92.2 %);
  timings given as ranges across runs and load.

Core check (same machine, same day, under one shared heavy-job lock):

| | main `e976abf` | after the merges |
|---|---|---|
| `uv run pytest` | 12 passed, 18.00 s | 37 passed, 21.10 s |
| stdio end-to-end render test | 16.25 s | 16.39 s |
| hero `scripts/make_demo.py` (MV take only, as on main) | 95.0 s | 95.4 s |
| `dance.vmd` sha256 | `71695c86…` | `379cfd28…` (beat accent, on purpose) |
| `lipsync.vmd` sha256 | `43fa2bbc…` | `43fa2bbc…` (identical) |
| `camera.vmd` sha256 | `990e405c…` | `9591269c…` (framing solver, on purpose) |

The new `make_demo.py` also renders the fancam take (`camera_fancam.vmd` sha256 `356cbcc7…`).

## 0.1.0 — 2026-12-16

- First version: `analyze_song`, `generate_dance` (procedural, smpl), `make_lipsync_vmd`, `make_camera_vmd`,
  `render_preview`, `render_video`, `run_pipeline`, `job_status`, `inspect_model`, `check_model_terms`,
  `list_dance_moves`, `setup_backend`; CLI `odoru`; CC0 demo assets.
