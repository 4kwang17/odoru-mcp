# Works first try: readable errors, fail-fast checks, a Blender version gate, portable Blender, `odoru doctor`

Branch `alpha/first-try-reliability`. Baseline: `main` at `e976abf`. Nothing here is new to the field. Each item
below is a falsifiable reliability claim, measured against that baseline. Each measurement names the call or
command that produced it. The "after" side of the main cases is re-checked by `tests/test_first_run.py`.

## What changed for users

- **Every failure tells you the cause and the fix.** The MCP SDK (`mcp` 2.3.0, `tools/base.py:211-213`) turns any
  exception that is not a `ToolError` into the bare text `Error executing tool <name>`. On `main` every odoru error
  looked like that to the model. Now every tool (including tools added later through `register(mcp, jobs)`) is
  wrapped once at registration (`OdoruServer.add_tool`). The model sees the original cause plus a `Fix:` line.
  The CLI prints the same text and exits 1.
- **Bad input fails in the same call, before any work starts** (`preflight.py`). It catches:
  - missing files, with similar file names from the same folder;
  - a `.pmd`, a `.zip`/`.rar`/`.7z` archive or a VRM/glTF file passed as the model;
  - `engine='smpl'` without `smpl_motion`;
  - missing ffmpeg;
  - a missing, too old or broken Blender;
  - for `run_pipeline`, an unreadable model or missing MMD standard bones.

  `run_pipeline` no longer creates `out_dir` before checking its inputs.
- **Failed background jobs explain themselves.** `job_status` and the job list now show `error` and `hint`.
- **Blender >= 4.2 or a clear refusal.** MMD Tools 4.5.14 declares `blender_version_min = "4.2.0"` in its
  `blender_manifest.toml`. odoru searches `ODORU_BLENDER`, then PATH, then standard locations, then its own portable
  copy, and skips any Blender older than 4.2. If nothing usable is found, the error names the version and path.
  It also says that Ubuntu's apt package is too old: Launchpad lists `3.0.1+dfsg-7` for 22.04 and
  `4.0.2+dfsg-1ubuntu8` for 24.04. If `--version` prints no version but exits 0 (a custom build), odoru warns and
  continues. If it prints no version and fails, that Blender is reported as not running.
- **One command for Blender on Linux x64:** `odoru setup --download-blender` (MCP: the `download_blender` tool, a
  background job). It downloads the official `blender-4.5.18-linux-x64.tar.xz` (377,791,068 bytes) into
  `~/.cache/odoru/blender`. The sha256 is pinned in code and checked against the published
  `blender-4.5.18.sha256` before the download (if that file cannot be fetched, only the pinned value is used,
  with a warning). The tarball is deleted after extraction. Your own Blender
  configuration is not touched. On macOS and Windows nothing is downloaded: you get the official download page.
- **Demo inputs over MCP:** the `make_demo_assets(out_dir)` tool writes the CC0 mannequin `.pmx`, the 15.5 s
  128 BPM song and its vocal stem in 0.43 s. It returns a ready draft `run_pipeline` call. The `try_odoru` prompt
  walks a client through demo assets, backend check, a 4 s draft and then the full take.
- **`odoru doctor`** checks ffmpeg/ffprobe, Blender (version and source), MMD Tools and the cache. It prints the
  per-OS install command for anything missing and exits 1 on failure. It also prints MCP configs with absolute
  paths (server executable, `ODORU_BLENDER`, a PATH that contains ffmpeg) for Claude Code, Claude Desktop, Cursor
  and VS Code. `--json` gives the same report machine-readable; `--render-proof` also renders a 2 s draft and
  ffprobes it.
- **Smaller fixes:**
  - `render_preview` takes `engine` (`eevee` | `workbench` | `cycles`, default `eevee`); it used to hardcode
    EEVEE.
  - `odoru pipeline` gains `--engine`, `--smpl-motion`, `--look`, `--camera-style` and `--expressions`
    (`run_pipeline` already had these parameters).
  - The `run_pipeline` description now says "standard VMD files (tested in Blender MMD Tools)" instead of
    claiming MMD/MMM/player compatibility that was never tested.
  - The deferred `tools_vrm` module is no longer probed.

```bash
odoru doctor                                  # what is missing + configs with absolute paths
odoru setup --download-blender                # Linux x64: portable Blender 4.5 LTS + MMD Tools + engine probe
odoru demo-assets --out-dir ~/odoru-demo
odoru pipeline --song ~/odoru-demo/odoru_demo_song.wav --model ~/odoru-demo/mannequin/odoru_mannequin.pmx \
  --vocals ~/odoru-demo/odoru_demo_vocals.wav --out-dir ~/odoru-demo/draft --start 7 --duration 4 --scale 20 --quality draft
```

## Before / after

Before = `main` e976abf. After = this branch. Each case was called over stdio with the official SDK client
(`mcp.client.client.Client`) unless the table says "in-process". In-process means the same tool code path,
called with `Client(server.mcp)`.

| Case | Before (main) | After (branch) |
|---|---|---|
| `inspect_model` on a missing `…/missing/miku.pmd` | `Error executing tool inspect_model` | `model_path not found: …/miku.pmd` + `Fix: pass the absolute path of an existing file. The folder … does not exist either. Note: PMD is the older MikuMikuDance format; …` |
| `inspect_model` on a text file named `notes.pmx` | `Error executing tool inspect_model` | `model_path is not a PMX file (no PMX header): …` + `Fix: pass the .pmx file of an MMD model (PMX 2.0/2.1).` |
| `analyze_song` on a missing `.mp3` | `Error executing tool analyze_song` | `song_path not found: …` + `Fix: …` |
| `generate_dance(engine='smpl')` without `smpl_motion` | `Error executing tool generate_dance` (after 1.58 s) | `engine='smpl' needs smpl_motion.` + `Fix: pass smpl_motion=… or use engine='procedural'` (0.001 s) |
| `render_preview` with a missing `dance_vmd` | `Error executing tool render_preview` | `dance_vmd not found: …` + `Fix: …` |
| **Scout cases with a cause and `\nFix:`** | **0 / 5** | **5 / 5** |
| `run_pipeline` with a missing song | not an error: returns a `running` job in 0.002 s; `out_dir` **created**; the job fails later; `job_status` shows only `FileNotFoundError: …`; the job list has no error field | `isError` in **0.001 s**; `out_dir` **not created**; `Fix: … Similar files in that folder: …/song.wav` |
| Background job that fails after preflight (corrupt WAV, `render=false`) | `error` in `job_status` only | `error` + `hint` in `job_status` **and** in the job list (test) |
| `setup_backend` with `ODORU_BLENDER` = a stub printing `Blender 4.0.2` (in-process) | not an error: `ok: false`, `"MMD Tools install failed:\nBlender 4.0.2"` after 3.4 s (it had already downloaded MMD Tools); renders would have used the stub | `isError` in 0.016 s: `Blender 4.0.2 at … (ODORU_BLENDER) is too old: odoru needs Blender >= 4.2. …` + `Fix: on Linux x64 run odoru setup --download-blender … Ubuntu's apt package is too old (22.04 ships 3.0.1, 24.04 ships 4.0.2) …` |
| `inspect_model` on a `.zip` (in-process) | `Error executing tool inspect_model` | `not a PMX file (a zip archive)` + `Fix: extract it first and pass the .pmx inside …` |
| `inspect_model` on a file with a real `Pmd` header (in-process) | `Error executing tool inspect_model` | `is a PMD model, not PMX` + `Fix: … PMXEditor … or Blender MMD Tools …` |
| `analyze_song` with no ffmpeg on PATH (in-process) | `Error executing tool analyze_song` | `ffmpeg not found on PATH …` + `Fix: install ffmpeg: sudo apt install ffmpeg (Fedora: …, Arch: …) …` |
| CLI `odoru pipeline` with a missing `--song` | exit 1 in 0.35 s with a 16-line Python traceback ending in `FileNotFoundError: song not found: …`; `out_dir` **created** | exit 1 in 0.53 s, `song_path not found …` + `Fix: …`, `out_dir` **not created** |
| Fresh Linux x64 account with no Blender | no automated path (install Blender yourself) | **one command**: `odoru setup --download-blender` 45.6 s, then a 4 s draft in 33.6 s, ffprobe `h264` + `aac`, 4.000 s (details below) |

### Fresh-account run (Linux x64, this machine)

The account was simulated with `bwrap`: the snap Blender in `/snap/bin` was hidden, `ODORU_HOME` was empty, and
`~/.cache/odoru` (song analysis and stem caches) was replaced by an empty folder. No `ODORU_BLENDER`, no wrapper.
Every command ran as `bwrap --dev-bind / / --bind <empty dir> /snap/bin --bind <empty dir> ~/.cache/odoru -- odoru …`,
with `/snap/bin` removed from PATH.

1. `odoru doctor` → `[FAIL] blender: no Blender >= 4.2 found` with the fix, exit 1.
2. `odoru setup` (no download) → `ok: false`, `Blender not found (odoru needs Blender >= 4.2).\nFix: …`, exit 1.
3. `odoru setup --download-blender` → exit 0 in **45.6 s**.
   - Download: 377,791,068 bytes in 33.8 s.
   - sha256: `1109ac2261edee8d1074283ddefc6f150a7590e1d6c73ac00144ce64cc81ffad`; `published_sha256_checked: true`.
   - The tarball was deleted after extraction.
   - MMD Tools 4.5.14 was installed and the EEVEE probe passed: `engine_ok: true`.
4. `odoru demo-assets` + `odoru pipeline … --start 7 --duration 4 --scale 20 --quality draft` → exit 0 in
   **33.6 s**.
   - The render took 31.4 s with `…/blender-4.5.18-linux-x64/blender`.
   - ffprobe: `h264`, `aac`, `duration=4.000000`.
5. Over MCP (SDK client, stdio, same sandbox):
   - `setup_backend` → `ok: true`, `source: portable (ODORU_HOME)`.
   - `download_blender` → job `done` in 2.0 s: `portable Blender 4.5.18 already installed`, then the probe ran,
     `engine_ok: true`.
6. `odoru doctor` → all `ok`, exit 0. The portable copy takes 1166 MB.

An earlier, interrupted run of this branch measured 104.7 s for setup and 69.7 s for the draft. That run used slightly older `setup()` code and a
render lock wrapper. Both times depend on network speed and on load from the shared machine. The claim is "one
command, then a draft renders", not a fixed number of seconds.

After that run, one more change touched `locate_blender` (the broken-Blender rule below). It only affects a
Blender whose `--version` prints no version and fails. The download and setup code is unchanged since the run.

## Rule bugs found and fixed (each has a regression test)

- **A Blender that cannot run was classed as an "unparseable version".** Found with `odoru doctor` under a reduced
  PATH. The snap wrapper printed `/snap/blender/8106/blender-wrapper: 11: mkdir: not found` and exited with status
  127. odoru only warned, then renders failed later as an opaque `Blender job failed`. Now that Blender is skipped
  (PATH, standard locations) or reported (`ODORU_BLENDER`) as not running, with the exit status, its output and
  the doctor fix. Test: `test_failing_blender_is_not_treated_as_unparseable_version`.
- **The hint rules matched the bare word `blender`.** A missing model under `~/blender/` got "install Blender"
  instead of the file-path fix. This was found by the earlier agent on this branch. Test:
  `test_blender_folder_in_path_is_not_a_blender_error`.
- A failed job was marked `failed` before its `hint` was set, so a poll could see `failed` with no hint. It is now
  marked last. This is an ordering fix, not a rule, so it has no separate test.

## Schema freeze

`list_tools` was dumped on `main` and on this branch over stdio. Each `inputSchema` was serialised with
`json.dumps(sort_keys=True)` and compared.

- 11 of the 12 existing tools have **byte-identical** input schemas. The 12th, `render_preview`, differs only by
  the additive optional `engine`.
- `outputSchema` and `annotations` are identical for all 12.
- Only these descriptions changed: `setup_backend`, `render_preview`, `render_video`, `run_pipeline`.
- New tools: `download_blender` and `make_demo_assets`. New prompt: `try_odoru`.

```diff
 render_preview.inputSchema.properties
+  "engine": {
+   "default": "eevee",
+   "enum": ["eevee", "workbench", "cycles"],
+   "title": "Engine",
+   "type": "string"
+  },
```

New tool schemas:

```json
download_blender: {"properties": {"engine": {"default": "eevee", "enum": ["eevee", "workbench", "cycles"], "title": "Engine", "type": "string"}}, "type": "object"}
make_demo_assets: {"properties": {"out_dir": {"description": "Absolute local folder (created if missing)", "title": "Out Dir", "type": "string"}}, "required": ["out_dir"], "type": "object"}
```

The portable download is a separate `download_blender` tool, not a `download_blender=true` flag on
`setup_backend`. That keeps `setup_backend`'s schema frozen, and it makes a ~378 MB download an explicit call that
a client can show for approval.

## Client start-up timeouts: claude-code #16837 and #46519

Both issues are about **server start-up** (the `initialize` handshake). Neither is about how long a tool call may
run. We did not measure any client's tool-call timeout, and we make no claim about one.

- [anthropics/claude-code#16837](https://github.com/anthropics/claude-code/issues/16837) (closed 2026-10-18,
  completed): `MCP_TIMEOUT` values above 60 s were not applied to the `initialize` request. The maintainer's closing
  comment says the fix shipped in Claude Code **2.1.227** (mid-August 2026). Before that version, a server that
  took more than 60 s to start failed whatever `MCP_TIMEOUT` was set to.
- [anthropics/claude-code#46519](https://github.com/anthropics/claude-code/issues/46519) (closed 2026-05-24 as not
  planned, by the stale bot): Cowork's cloud silently dropped uvx-based plugin servers whose first start
  (downloading packages) took longer than its start-up window. No fix is stated in the issue.

Why this matters for odoru: the first `uvx` start downloads numpy, scipy, librosa, numba/llvmlite, scikit-learn
and others. We measured it on this machine with `uvx --python 3.12 --from <checkout> odoru-mcp`, an empty
`UV_CACHE_DIR` and an empty `UV_PYTHON_INSTALL_DIR`, timing until `list_tools` returned:

- cold start: **35.9 s** (468 MB of uv cache and 109 MB of Python downloaded);
- warm start: **0.5 s**.

On a slower link the cold start can pass 60 s. The safe order is to warm the cache first, which also prints the
config to paste:

```bash
uvx --from git+https://github.com/4kwang17/odoru-mcp odoru doctor    # downloads once, checks, prints configs
```

The `git+https` form was not run: the public repo does not exist yet. The local-path equivalent was run. Without
`--python`, uv picked a compatible interpreter on this machine even though its default is 3.14 (the project
requires < 3.14).

Long work never blocks a tool call. Renders, `run_pipeline` and the Blender download run as background jobs that
return a `job_id` at once.

## Other measurements

- **GUI-like launch.** With `PATH=/usr/bin:/bin` and no shell profile, a relative `uvx --from … odoru-mcp` config
  fails to start (`FileNotFoundError: 'uvx'`). The Claude Desktop and Cursor entries printed by `odoru doctor --json`
  start and list 14 tools. They run `make_demo_assets`, `analyze_song` (ffmpeg found through the config's PATH)
  and a `setup_backend(engine='workbench')` probe (`ODORU_BLENDER=/snap/bin/blender`, `ok: true`). Wall times: 6.5 s
  and 3.6 s. The VS Code `--add-mcp` payload parses, and the Claude Code command's server executable exists. The
  client apps themselves were not run.
- **`render_preview(engine='workbench', scale_percent=10)`.** One call over stdio, using the demo assets and the
  hero VMDs, at times 6.0 s and 9.0 s. Result: `isError=false` in 4.6 s wall; content
  `[text, image, image]` (JPEG 16.7 KB and 22.3 KB); 108x192 frames.
- **`odoru pipeline --help`** lists the new flags.
  - `odoru pipeline --no-render --camera-style calm` on the demo assets (start 3 s, duration 12.5 s) exited 0 in
    2.5 s.
  - Its three VMDs are byte-identical to the hero VMDs. The camera is identical too, because on this 15.5 s demo
    song `calm` and `dynamic` produce the same shot plan once vocal activity is known. Without vocal activity,
    `plan_shots` differs in the last shot. This is camera.py behaviour, which this package does not own.
  - The flags reach `api.run_pipeline`: `camera_style='calm'`, `look='mmd'` and `expressions=[…]` were checked by
    spying on the call.
- **`odoru doctor` on this machine:** every check `ok`, exit 0; it prints all four client configs with absolute
  paths. With an empty PATH it prints `[FAIL] ffmpeg: ffmpeg not found on PATH`, the install command for this OS,
  and exits 1 (test `test_doctor_names_missing_ffmpeg`).
- **`odoru doctor --render-proof`** with an empty `ODORU_HOME`: `[ok] render proof: …/doctor/proof/video.mp4:
  aac, h264, 2.00 s, 9 s wall`, exit 0, 10.4 s for the whole command. MMD Tools was downloaded on the way.

## Tests (lean: one per rule, plus the regression tests)

`tests/test_first_run.py`, no Blender render and no network:

| Test | Rule |
|---|---|
| `test_missing_model_error_reaches_llm` | the 5 scout cases over stdio: cause + `\nFix:`; tools added later via `register()` get the same handling |
| `test_run_pipeline_bad_path_fails_fast` | same-call error < 1 s, no `out_dir`; a failed job shows `error` + `hint` in `job_status` and in the list |
| `test_old_blender_is_rejected_with_clear_error` | a `Blender 4.0.2` stub on PATH or in `ODORU_BLENDER` is rejected by `setup_backend` and `render_video` with the version, `>= 4.2`, `22.04`/`24.04` and `--download-blender`; unparseable output only warns |
| `test_doctor_names_missing_ffmpeg` | doctor names ffmpeg and the per-OS install command, exit != 0 |
| `test_blender_folder_in_path_is_not_a_blender_error` | regression: the `blender` substring rule bug |
| `test_failing_blender_is_not_treated_as_unparseable_version` | regression: the broken-Blender rule bug |

`tests/test_e2e_mcp.py` now gets its inputs from the `make_demo_assets` tool. The rest of it is unchanged.

## Core baseline (do not harm the core)

The pre-change baseline was archived on `main` e976abf and not re-run:

- pytest: 12 passed in 48.67 s (wall 50.4 s);
- e2e: 20.4 s;
- `scripts/make_demo.py`: 148.7 s wall;
- hero VMD sha256 `71695c86…` (dance), `43fa2bbc…` (lipsync), `990e405c…` (camera).

After all changes, under the heavy lock, the suite and the hero ran once each:

| | Baseline (main e976abf, archived) | After (this branch, one run) |
|---|---|---|
| `uv run pytest -q` | 12 passed in 48.67 s (wall 50.4 s) | **18 passed in 22.89 s** (wall 23.4 s) |
| e2e `test_mcp_stdio_pipeline` (call) | 20.37 s | **19.58 s**; it now also calls `make_demo_assets` over MCP and runs the preflight checks (limit +10 %: 22.4 s) |
| hero `scripts/make_demo.py` (12.5 s shorts take over stdio) | 148.7 s wall | **105.3 s** wall (flag at 170 s) |
| hero `dance.vmd` sha256 | `71695c86c635a5ae8694b8b81d71f6ad9735ebb31ea1f45b586432198d5b78d2` | identical |
| hero `lipsync.vmd` sha256 | `43fa2bbc1f1269c32db31335435875ea224f0925e5c934787a351b243b772313` | identical |
| hero `camera.vmd` sha256 | `990e405c369d154100ecc78a99a1fc6d605d76521f61c343fa12a338fdbef34c` | identical |

The re-rendered `docs/demo.mp4` and `docs/demo.gif` were discarded (`git restore docs/`). The committed hero media
are unchanged.

Read the lower times as "no regression", not as a speed-up. This branch does no performance work, and the two runs
were taken under different load on a shared machine. A likely but untested reason for the slower baseline suite:
it ran 4 minutes after the worktree's `.venv` was created, so librosa's numba JIT cache was probably cold.

## Not tested (and not claimed)

- **macOS and Windows.** Their install hints, standard locations and the "download page instead" path of
  `download_blender` were never executed.
- **Linux arm64.** There is no portable download for it.
- **Real Ubuntu apt Blender 3.0.1 and 4.0.2 binaries.** A shell stub printing `Blender 4.0.2` was used. That MMD
  Tools 4.5.14 rejects them comes from its manifest (`blender_version_min = "4.2.0"`), not from a run.
- **The Claude Desktop, Cursor and VS Code apps.** Their configs were launched with the SDK client under a GUI-like
  PATH, not inside the apps. Claude Code's `claude mcp add` line was only checked for its executable path.
- **`uvx --from git+https://github.com/4kwang17/odoru-mcp`.** The repo is not public yet.
- **The song-analysis cache.** It still lives in `~/.cache/odoru/analysis` even when `ODORU_HOME` is set (api.py,
  owned by another package). `odoru doctor` reports its size but cannot move it.
