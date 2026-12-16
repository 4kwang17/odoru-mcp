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
    s.add_argument("--style", default="dynamic", choices=["dynamic", "calm"])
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
    s.add_argument("--resolution", default="shorts", choices=["shorts", "landscape", "square"])
    s.add_argument("--scale", type=int, default=100)
    s.add_argument("--quality", default="standard", choices=["draft", "standard", "high"])
    s.add_argument("--palette", default="dusk", choices=["dusk", "night"])
    s.add_argument("--render-engine", default="eevee", choices=["eevee", "workbench", "cycles"],
                   help="Blender engine (cycles/workbench if EEVEE does not run headless here)")
    s.add_argument("--separation", default="auto", choices=["auto", "demucs", "dsp", "none"])
    s.add_argument("--stage")
    s.add_argument("--vocals", help="a cappella / vocal stem for lip sync (skips separation)")
    s.add_argument("--choreography", help="JSON list or file: [{start,move,beats,intensity,mirror}]")
    s.add_argument("--shots", help="JSON list or file: [{start,shot,move,yaw,elevation,zoom}]")
    s.add_argument("--no-render", action="store_true")
    s.add_argument("--no-fix", nargs="*", choices=fix_names)
    s = sub.add_parser("demo-assets", help="write the CC0 demo mannequin .pmx and synth song")
    s.add_argument("--out-dir", required=True)

    a = ap.parse_args(argv)
    if a.cmd == "setup":
        from . import blender

        r = blender.probe(a.engine)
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
                             vocal_separation=a.separation, resolution=a.resolution, scale_percent=a.scale,
                             palette=a.palette, render_engine=a.render_engine, quality=a.quality,
                             fixups=_fixups(a), start=a.start,
                             duration=a.duration, stage=a.stage, render=not a.no_render, vocals_path=a.vocals,
                             choreography=_json_arg(a.choreography), shots=_json_arg(a.shots), progress=_progress)
    elif a.cmd == "demo-assets":
        from .demo_assets import make_mannequin, make_song

        d = Path(a.out_dir)
        r = {"model": str(make_mannequin(d / "mannequin" / "odoru_mannequin.pmx")),
             "song": str(make_song(d / "odoru_demo_song.wav", d / "odoru_demo_vocals.wav")),
             "vocals": str(d / "odoru_demo_vocals.wav"), "license": "CC0 1.0 (generated by code)"}
    else:  # pragma: no cover
        ap.error("unknown command")
        return 2
    print(json.dumps(r, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
