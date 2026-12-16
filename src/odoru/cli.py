"""Plain CLI next to the MCP server (for shell scripts, n8n Execute Command nodes, CI, GPU boxes).
Every command prints JSON on stdout; progress goes to stderr."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _progress(stage: str, frac: float, msg: str = "") -> None:
    print(f"[{frac * 100:5.1f}%] {stage}: {msg}", file=sys.stderr, flush=True)


def _json_arg(s: str | None):
    if not s:
        return None
    p = Path(s)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else json.loads(s)


def _fixups(a) -> dict | None:
    if not getattr(a, "no_fix", None):
        return None
    return {k: False for k in a.no_fix}


def main(argv: list[str] | None = None) -> int:
    from . import api

    ap = argparse.ArgumentParser(prog="odoru", description="Song + PMX -> dance.vmd, lipsync.vmd, camera.vmd -> MP4 (headless Blender)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, song=True, model=True):
        if song:
            p.add_argument("--song", required=True)
        if model:
            p.add_argument("--model", required=True)
        p.add_argument("--start", type=float, default=0.0)
        p.add_argument("--duration", type=float)

    fix_names = ["foot_grounding", "clamp_limbs", "physics_substeps", "physics_warmup", "inflate_colliders"]
    s = sub.add_parser("setup", help="find Blender, install MMD Tools into odoru's own user dir, probe the engine")
    s.add_argument("--engine", default="eevee", choices=["eevee", "workbench", "cycles"])
    s.add_argument("--download-blender", action="store_true",
                   help="Linux x64: fetch the official Blender 4.5 LTS (sha256-pinned, ~378 MB) into ODORU_HOME first; "
                        "elsewhere print where to download it")
    s = sub.add_parser("doctor", help="check ffmpeg, Blender, MMD Tools, cache; print MCP client configs with absolute paths")
    s.add_argument("--render-proof", action="store_true", help="also render a 2 s draft of the demo and ffprobe it")
    s.add_argument("--json", action="store_true", help="machine-readable report")
    s = sub.add_parser("inspect", help="bones, morphs, physics and terms summary of a .pmx")
    s.add_argument("model")
    s = sub.add_parser("terms", help="quote terms-of-use clauses (AI use, redistribution, video, credit...)")
    s.add_argument("model")
    s = sub.add_parser("analyze", help="bpm, beats, downbeats, sections, drops")
    common(s, model=False)
    s.add_argument("--out")
    sub.add_parser("moves", help="list procedural dance moves")
    s = sub.add_parser("lipsync", help="song -> lipsync.vmd")
    common(s, model=False)
    s.add_argument("--model")
    s.add_argument("--out", required=True)
    s.add_argument("--separation", default="auto", choices=["auto", "demucs", "dsp", "none"])
    s.add_argument("--gain", type=float, default=1.0)
    s.add_argument("--no-blink", action="store_true")
    s.add_argument("--expressions", help="JSON list or file: [{start,end,emotion,weight}]")
    s.add_argument("--vocals", help="a cappella / vocal stem (skips separation)")
    s = sub.add_parser("dance", help="song + model -> dance.vmd")
    common(s)
    s.add_argument("--out", required=True)
    s.add_argument("--engine", default="procedural", choices=["procedural", "smpl"])
    s.add_argument("--style", default="cute", choices=["cute", "cool", "energetic"])
    s.add_argument("--energy", type=float, default=0.6)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--choreography", help="JSON list or file: [{start,move,beats,intensity,mirror}]")
    s.add_argument("--smpl-motion")
    s.add_argument("--smpl-fps", type=float)
    s.add_argument("--smpl-up", default="y", choices=["y", "z"])
    s.add_argument("--no-fix", nargs="*", choices=fix_names)
    s = sub.add_parser("camera", help="song + model + dance.vmd -> camera.vmd")
    common(s)
    s.add_argument("--dance", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--aspect", default="9:16")
    s.add_argument("--style", default="dynamic", choices=["dynamic", "calm", "fancam"],
                   help="dynamic/calm: MV cuts on downbeats; fancam: one uncut take")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--lipsync")
    s.add_argument("--shots", help="JSON list or file: [{start,shot,move,yaw,elevation,zoom}]")
    for name in ("render", "preview"):
        s = sub.add_parser(name, help="render MP4" if name == "render" else "render still frames")
        common(s)
        s.add_argument("--out", required=True, help="output .mp4 (preview: path prefix)")
        s.add_argument("--dance")
        s.add_argument("--lipsync")
        s.add_argument("--camera")
        s.add_argument("--stage")
        s.add_argument("--resolution", default="shorts", choices=["shorts", "landscape", "square"])
        s.add_argument("--scale", type=int, default=100 if name == "render" else 40)
        s.add_argument("--look", default="toon", choices=["toon", "mmd"])
        s.add_argument("--palette", default="dusk", choices=["dusk", "night"])
        s.add_argument("--engine", default="eevee", choices=["eevee", "workbench", "cycles"])
        s.add_argument("--quality", default="standard", choices=["draft", "standard", "high"])
        s.add_argument("--no-physics", action="store_true")
        s.add_argument("--no-fix", nargs="*", choices=fix_names)
        if name == "preview":
            s.add_argument("--times", required=True, help="comma separated seconds, e.g. 1,4.5,9")
    s = sub.add_parser("pipeline", help="one shot: 3 VMDs + MP4 into --out-dir")
    common(s)
    s.add_argument("--out-dir", required=True)
    s.add_argument("--style", default="cute", choices=["cute", "cool", "energetic"])
    s.add_argument("--energy", type=float, default=0.6)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--engine", default="procedural", choices=["procedural", "smpl"],
                   help="dance engine (smpl: retarget the --smpl-motion file)")
    s.add_argument("--smpl-motion", help=".pkl/.npz with smpl_poses + smpl_trans (needed by --engine smpl)")
    s.add_argument("--smpl-fps", type=float, help="fps of --smpl-motion when the file has no fps key (AIST++: 60)")
    s.add_argument("--smpl-up", default="y", choices=["y", "z"])
    s.add_argument("--resolution", default="shorts", choices=["shorts", "landscape", "square"])
    s.add_argument("--scale", type=int, default=100)
    s.add_argument("--quality", default="standard", choices=["draft", "standard", "high"])
    s.add_argument("--look", default="toon", choices=["toon", "mmd"])
    s.add_argument("--palette", default="dusk", choices=["dusk", "night"])
    s.add_argument("--camera-style", default="dynamic", choices=["dynamic", "calm", "fancam"])
    s.add_argument("--render-engine", default="eevee", choices=["eevee", "workbench", "cycles"],
                   help="Blender engine (cycles/workbench if EEVEE does not run headless here)")
    s.add_argument("--separation", default="auto", choices=["auto", "demucs", "dsp", "none"])
    s.add_argument("--stage")
    s.add_argument("--vocals", help="a cappella / vocal stem for lip sync (skips separation)")
    s.add_argument("--choreography", help="JSON list or file: [{start,move,beats,intensity,mirror}]")
    s.add_argument("--shots", help="JSON list or file: [{start,shot,move,yaw,elevation,zoom}]")
    s.add_argument("--expressions", help="JSON list or file: [{start,end,emotion,weight}]")
    s.add_argument("--no-render", action="store_true")
    s.add_argument("--no-fix", nargs="*", choices=fix_names)
    s = sub.add_parser("review", help="check a take without rendering: framing, cuts, feet, mouth, beats + storyboard PNG")
    common(s)
    s.add_argument("--dance", required=True)
    s.add_argument("--camera", required=True)
    s.add_argument("--out", help="storyboard PNG (default: <camera>_review.png)")
    s.add_argument("--aspect", default="9:16", choices=["9:16", "16:9", "1:1"])
    s.add_argument("--lipsync")
    s.add_argument("--vocals")
    s.add_argument("--grid-bpm", type=float, help="true tempo, if known: also score cuts/beats against that grid")
    s.add_argument("--grid-offset", type=float, default=0.0, help="song time (s) of a bar-1 downbeat of that grid")
    s = sub.add_parser("demo-assets", help="write the CC0 demo mannequin .pmx and synth song")
    s.add_argument("--out-dir", required=True)

    a = ap.parse_args(argv)
    if a.cmd == "doctor":
        from . import doctor

        return doctor.main(render_proof=a.render_proof, as_json=a.json)
    try:
        _preflight(a)
        r = _dispatch(a, api)
    except Exception as e:  # noqa: BLE001  - the same cause + fix text the MCP tools return
        from .errors import ToolError, to_tool_error

        print(f"odoru {a.cmd}: {e if isinstance(e, ToolError) else to_tool_error(e, a.cmd)}", file=sys.stderr)
        return 1
    print(json.dumps(r, ensure_ascii=False, indent=1, default=str))
    return 0 if not (isinstance(r, dict) and r.get("ok") is False) else 1


# CLI command -> MCP tool name, and CLI option -> tool parameter name, so the CLI runs the same preflight checks
# (missing files, PMD/archives, smpl_motion, ffmpeg, Blender >= 4.2) before any output folder is created.
_TOOL_OF = {"pipeline": "run_pipeline", "render": "render_video", "preview": "render_preview", "dance": "generate_dance",
            "camera": "make_camera_vmd", "lipsync": "make_lipsync_vmd", "analyze": "analyze_song",
            "inspect": "inspect_model", "terms": "check_model_terms", "review": "review_take"}
_PARAM_OF = {"song": "song_path", "model": "model_path", "vocals": "vocals_path", "stage": "stage_path",
             "dance": "dance_vmd", "lipsync": "lipsync_vmd", "camera": "camera_vmd", "smpl_motion": "smpl_motion",
             "engine": "engine"}


def _preflight(a) -> None:
    tool = _TOOL_OF.get(a.cmd)
    if tool is None:
        return
    from . import preflight

    args = {_PARAM_OF[k]: v for k, v in vars(a).items() if k in _PARAM_OF}  # None = not given
    if a.cmd == "pipeline":
        args["render"] = not a.no_render
    if tool in preflight.RENDER_TOOLS:
        args.pop("engine", None)  # render/preview --engine is the Blender engine, not the dance engine
    preflight.check(tool, args)


def _dispatch(a, api):
    if a.cmd == "setup":
        from . import blender

        r = blender.setup(a.engine, download=a.download_blender, progress=_progress)
    elif a.cmd == "inspect":
        r = api.inspect_model(a.model)
    elif a.cmd == "terms":
        r = api.check_model_terms(a.model)
    elif a.cmd == "analyze":
        from .audio import summary

        full = api.analyze_song(a.song, a.start, a.duration, a.out)
        r = summary(full) | {"json": full.get("json")}
    elif a.cmd == "moves":
        from .dance.procedural import MOVES

        r = {k: {"tier": m.tier, "cycle_beats": m.cycle, "description": m.description} for k, m in MOVES.items()}
    elif a.cmd == "lipsync":
        from .lipsync import make_lipsync

        morphs, name = None, ""
        if a.model:
            m, _ = api.load_model(a.model)
            morphs, name = m.morph_names(), m.name
        expr = _json_arg(a.expressions)
        secs = None if expr is not None else api.analyze_song(a.song, a.start, a.duration)["sections"]
        r = make_lipsync(a.song, a.out, morphs, a.separation, a.gain, not a.no_blink, 0, a.start, a.duration, expr,
                         secs, 30.0, name, a.vocals)
    elif a.cmd == "dance":
        r = api.generate_dance(a.song, a.model, a.out, a.engine, a.style, a.energy, a.seed, _json_arg(a.choreography),
                               a.smpl_motion, a.smpl_fps, a.smpl_up, _fixups(a), a.start, a.duration, _progress)
    elif a.cmd == "camera":
        r = api.make_camera_vmd(a.song, a.model, a.dance, a.out, a.aspect, a.style, a.seed, 30, _json_arg(a.shots),
                                a.lipsync, a.start, a.duration)
    elif a.cmd in ("render", "preview"):
        times = [float(t) for t in a.times.split(",")] if a.cmd == "preview" else None
        out = a.out if a.cmd == "render" else a.out + ".mp4"
        r = api.render_video(a.model, a.song, out, a.dance, a.lipsync, a.camera, a.stage, a.resolution, a.scale, a.look,
                             a.palette, a.engine, a.quality, _fixups(a), a.start, a.duration, not a.no_physics,
                             preview_times=times, progress=_progress)
    elif a.cmd == "pipeline":
        r = api.run_pipeline(a.song, a.model, a.out_dir, style=a.style, energy=a.energy, seed=a.seed,
                             engine=a.engine, smpl_motion=a.smpl_motion, smpl_fps=a.smpl_fps,
                             smpl_up_axis=a.smpl_up, vocal_separation=a.separation, camera_style=a.camera_style, resolution=a.resolution,
                             scale_percent=a.scale, look=a.look, palette=a.palette, render_engine=a.render_engine,
                             quality=a.quality, fixups=_fixups(a), start=a.start,
                             duration=a.duration, stage=a.stage, render=not a.no_render, vocals_path=a.vocals,
                             choreography=_json_arg(a.choreography), shots=_json_arg(a.shots),
                             expressions=_json_arg(a.expressions), progress=_progress)
    elif a.cmd == "review":
        from .review import review_take

        cam = Path(a.camera)
        r = review_take(a.song, a.model, a.dance, cam, a.out or cam.with_name(cam.stem + "_review.png"),
                        {"9:16": 9 / 16, "16:9": 16 / 9, "1:1": 1.0}[a.aspect], a.lipsync, a.vocals, None, a.start,
                        a.duration, a.grid_bpm, a.grid_offset)
    elif a.cmd == "demo-assets":
        from .demo_assets import make_mannequin, make_song

        d = Path(a.out_dir)
        r = {"model": str(make_mannequin(d / "mannequin" / "odoru_mannequin.pmx")),
             "song": str(make_song(d / "odoru_demo_song.wav", d / "odoru_demo_vocals.wav")),
             "vocals": str(d / "odoru_demo_vocals.wav"), "license": "CC0 1.0 (generated by code)"}
    else:  # pragma: no cover
        raise ValueError(f"unknown command {a.cmd}")
    return r


if __name__ == "__main__":
    sys.exit(main())
