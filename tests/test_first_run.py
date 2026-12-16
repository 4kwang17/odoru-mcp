"""First-run reliability: errors reach the LLM with a cause and a fix, bad inputs fail in the same call, old
Blender is rejected by name, doctor names a missing ffmpeg. No Blender render, no network."""

import json
import os
import sys
import time

import anyio
import pytest
from mcp.client.client import Client
from mcp.client.stdio import StdioServerParameters

from odoru import blender, doctor, errors, server
from odoru.demo_assets import make_mannequin, make_song


def _text(r) -> str:
    return " ".join(getattr(c, "text", "") for c in r.content)


def _payload(r):
    sc = r.structured_content
    return sc.get("result", sc) if isinstance(sc, dict) else json.loads(_text(r))


def _stub_blender(d, first_line):
    d.mkdir(parents=True, exist_ok=True)
    p = d / "blender"
    p.write_text(f"#!/bin/sh\necho '{first_line}'\n")
    p.chmod(0o755)
    return p


def test_missing_model_error_reaches_llm(tmp_path):
    """The 5 scout cases over stdio with the SDK client: each names the cause and a fix (before: 5/5 returned only
    'Error executing tool <name>'). Tools added later via register(mcp, jobs) get the same treatment."""
    notpmx = tmp_path / "notes.pmx"
    notpmx.write_text("a readme, not a model")
    model = make_mannequin(tmp_path / "m" / "mannequin.pmx")
    song = make_song(tmp_path / "song.wav")
    cases = [
        ("inspect_model", {"model_path": str(tmp_path / "missing" / "miku.pmd")}, ["miku.pmd", "PMX"]),
        ("inspect_model", {"model_path": str(notpmx)}, ["not a PMX file", ".pmx"]),
        ("analyze_song", {"song_path": str(tmp_path / "missing_song.mp3")}, ["song_path not found", "absolute path"]),
        ("generate_dance", {"song_path": str(song), "model_path": str(model), "out_vmd": str(tmp_path / "d.vmd"),
                            "engine": "smpl"}, ["smpl_motion", "procedural"]),
        ("render_preview", {"model_path": str(model), "song_path": str(song), "times": [1.0],
                            "out_prefix": str(tmp_path / "pv"), "dance_vmd": str(tmp_path / "no.vmd")},
         ["dance_vmd not found", "no.vmd"]),
    ]

    async def run():
        params = StdioServerParameters(command=sys.executable, args=["-m", "odoru.server"], env=dict(os.environ))
        async with Client(params, read_timeout_seconds=120) as c:
            return [await c.call_tool(name, args) for name, args, _ in cases]

    for (name, _, needles), r in zip(cases, anyio.run(run)):
        t = _text(r)
        assert r.is_error and t.strip() != f"Error executing tool {name}", t
        assert "\nFix: " in t and all(n in t for n in needles), t

    def register(mcp, jobs):  # the convention optional tool modules use
        @mcp.tool(description="late tool")
        async def late_tool(thing_path: str) -> dict:
            raise ValueError("thing has no bones")

    srv = server.OdoruServer("late")
    register(srv, server.JOBS)
    thing = tmp_path / "thing.bin"
    thing.write_bytes(b"x")

    async def late():
        async with Client(srv) as c:
            return (await c.call_tool("late_tool", {"thing_path": str(tmp_path / "nope.bin")}),
                    await c.call_tool("late_tool", {"thing_path": str(thing)}))

    missing, raised = anyio.run(late)
    assert missing.is_error and "thing_path not found" in _text(missing)
    assert raised.is_error and "ValueError: thing has no bones\nFix: " in _text(raised)


def test_run_pipeline_bad_path_fails_fast(tmp_path):
    """Before: run_pipeline created out_dir and returned a 'running' job that failed later. Now: same-call error,
    no out_dir. A job that passes preflight but fails in the background shows its error in job_status()."""
    model = make_mannequin(tmp_path / "m" / "mannequin.pmx")
    corrupt = tmp_path / "corrupt.wav"
    corrupt.write_bytes(b"not audio at all")

    async def run():
        async with Client(server.mcp) as c:
            t0 = time.perf_counter()
            bad = await c.call_tool("run_pipeline", {"song_path": str(tmp_path / "nope.wav"),
                                                     "model_path": str(model), "out_dir": str(tmp_path / "out")})
            el = time.perf_counter() - t0
            job = _payload(await c.call_tool("run_pipeline", {"song_path": str(corrupt), "model_path": str(model),
                                                              "out_dir": str(tmp_path / "out2"), "render": False}))
            for _ in range(200):
                st = _payload(await c.call_tool("job_status", {"job_id": job["job_id"]}))
                if st["state"] in ("done", "failed"):
                    break
                await anyio.sleep(0.1)
            return bad, el, st, _payload(await c.call_tool("job_status", {}))

    bad, el, st, listing = anyio.run(run)
    assert bad.is_error and el < 1.0 and not (tmp_path / "out").exists()
    assert "song_path not found" in _text(bad) and "Fix:" in _text(bad)
    assert st["state"] == "failed" and st["hint"]
    entry = next(j for j in listing["jobs"] if j["job_id"] == st["job_id"])
    assert entry["error"] and entry["error"] == st["error"] and entry["hint"] == st["hint"]


def test_old_blender_is_rejected_with_clear_error(tmp_path, monkeypatch):
    old = _stub_blender(tmp_path / "old", "Blender 4.0.2")
    monkeypatch.setenv("ODORU_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(blender, "standard_locations", lambda: [])
    monkeypatch.delenv("ODORU_BLENDER", raising=False)
    monkeypatch.setenv("PATH", f"{old.parent}{os.pathsep}/usr/bin{os.pathsep}/bin")  # on PATH, nothing newer around
    with pytest.raises(blender.BlenderTooOld) as e:
        blender.require_blender()
    for needle in (str(old), "4.0.2", ">= 4.2", "22.04", "24.04", "--download-blender"):
        assert needle in str(e.value)

    monkeypatch.setenv("ODORU_BLENDER", str(old))
    model, song = tmp_path / "m.pmx", tmp_path / "s.wav"
    model.write_bytes(b"PMX " + bytes(60))
    song.write_bytes(b"RIFF")

    async def run():
        async with Client(server.mcp) as c:
            return (await c.call_tool("setup_backend", {}),
                    await c.call_tool("render_video", {"model_path": str(model), "song_path": str(song),
                                                       "out_mp4": str(tmp_path / "v.mp4")}))

    for r in anyio.run(run):
        assert r.is_error and "Blender 4.0.2" in _text(r) and ">= 4.2" in _text(r) and "--download-blender" in _text(r)

    odd = _stub_blender(tmp_path / "odd", "Bforartists custom build")  # unparseable: warn, do not block
    monkeypatch.setenv("ODORU_BLENDER", str(odd))
    info = blender.require_blender()
    assert info["exe"] == str(odd) and info["version"] == "unknown" and "could not parse" in info["warning"]


def test_doctor_names_missing_ffmpeg(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PATH", str(tmp_path))  # an empty folder: no ffmpeg
    code = doctor.main()
    out = capsys.readouterr().out
    assert code != 0
    assert "ffmpeg not found" in out and errors.FFMPEG_INSTALL[errors.os_key()] in out


def test_blender_folder_in_path_is_not_a_blender_error():
    """Regression: the first hint rules matched the bare word 'blender' + 'not found', so a model under
    ~/blender/ that was missing got 'install Blender' instead of the file-path fix."""
    hint = errors.hint_for(FileNotFoundError("model not found: /home/u/blender/miku.pmx"))
    assert hint.startswith(errors.FILE_HINT) and "download-blender" not in hint


def test_failing_blender_is_not_treated_as_unparseable_version(tmp_path, monkeypatch):
    """Regression: a Blender whose `--version` fails (the snap wrapper under a GUI client's reduced PATH prints
    'mkdir: not found' and exits 127) was classed as an unparseable version: a warning, then renders failed later
    as an opaque 'Blender job failed'. Now it is named as not running, with the doctor fix."""
    broken = tmp_path / "bin" / "blender"
    broken.parent.mkdir()
    broken.write_text("#!/bin/sh\necho 'blender-wrapper: 11: mkdir: not found' >&2\nexit 127\n")
    broken.chmod(0o755)
    monkeypatch.setenv("ODORU_BLENDER", str(broken))
    with pytest.raises(blender.BlenderBroken) as e:
        blender.require_blender()
    for needle in (str(broken), "status 127", "mkdir: not found", "odoru doctor"):
        assert needle in str(e.value)


def test_review_take_errors_carry_fix_line(tmp_path):
    """Regression: review_take raised its own ToolError, which wrap_tool passes through untouched, so a .wav given
    as model_path or a dance VMD given as camera_vmd came back without a 'Fix:' line (the CLI said 'probably an
    odoru bug'). Now both carry a fix like every other tool."""
    from odoru.vmd import BoneKey, Motion, write_vmd

    model = make_mannequin(tmp_path / "m" / "mannequin.pmx")
    song = make_song(tmp_path / "song.wav")
    dance = write_vmd(Motion("m", bones=[BoneKey("センター", 0)]), tmp_path / "dance.vmd")
    base = {"song_path": str(song), "model_path": str(model), "dance_vmd": str(dance), "start": 0.0, "duration": 2.0}

    async def run():
        async with Client(server.mcp) as c:
            return (await c.call_tool("review_take", base | {"model_path": str(song), "camera_vmd": str(dance)}),
                    await c.call_tool("review_take", base | {"camera_vmd": str(dance)}))

    swapped, no_cam = anyio.run(run)
    assert swapped.is_error and "must be a .pmx file" in _text(swapped) and "\nFix: " in _text(swapped)
    t = _text(no_cam)
    assert no_cam.is_error and "no camera keys" in t and "\nFix: pass the camera.vmd" in t, t


def test_doctor_counts_analyses_in_odoru_home(tmp_path, monkeypatch):
    """Regression: the analysis cache moved to $ODORU_HOME/analysis, but doctor still counted ~/.cache/odoru."""
    monkeypatch.setenv("ODORU_HOME", str(tmp_path / "home"))
    (tmp_path / "home" / "analysis").mkdir(parents=True)
    (tmp_path / "home" / "analysis" / "0123.json").write_text("{}")
    assert "1 cached song analyses" in doctor.check_cache()[0]["detail"]
