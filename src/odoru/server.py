"""odoru MCP server (stdio). The MCP client's model is the choreographer/director: every tool takes
structured cues (moves, shots, expressions) and falls back to deterministic rules when omitted.
No LLM or paid API is called from here."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Annotated, Any, Literal

import anyio
from pydantic import BaseModel, Field

from mcp.server.mcpserver import Image, MCPServer

from . import api
from .dance.procedural import MOVES
from .jobs import JobManager

INSTRUCTIONS = """odoru turns a song + an MMD model (.pmx) into three standard VMD files (dance, lip sync,
camera) and renders an MMD-style video headless in Blender with MMD Tools.
Typical flow: inspect_model (check bones + the modeler's terms: many JP/CN models forbid AI-related use; show
the quoted clauses to the user before rendering) -> analyze_song -> run_pipeline (one shot, background job) ->
job_status until done. Or step by step: generate_dance / make_lipsync_vmd / make_camera_vmd -> render_preview
(look at frames) -> render_video (background job). You are the choreographer and director: pass `choreography`,
`shots` and `expressions` built from analyze_song's sections/drops when you have an idea; otherwise rules decide.
All paths are local absolute paths. Times are seconds from the start of the (optionally trimmed) song."""

mcp = MCPServer("odoru", instructions=INSTRUCTIONS)
JOBS = JobManager(max_parallel=1)

Path_ = Annotated[str, Field(description="Absolute local file path")]


class ChoreoItem(BaseModel):
    start: float = Field(description="Start time in seconds (snapped to the nearest half beat)")
    move: str = Field(description=f"Move name, one of: {', '.join(MOVES)}")
    beats: float | None = Field(None, description="Length in beats (default: 8, or the move's cycle)")
    intensity: float = Field(0.7, ge=0, le=1, description="Amplitude 0..1")
    mirror: bool = Field(False, description="Swap left/right")


class ShotItem(BaseModel):
    start: float = Field(description="Shot start (s). Consecutive shots are hard cuts.")
    end: float | None = Field(None, description="Shot end (s); default = next shot's start")
    shot: Literal["wide", "full", "medium", "close", "low_hero", "high"] = "full"
    move: Literal["orbit", "drift", "dolly_in", "dolly_out", "push", "static"] = "drift"
    yaw: float | None = Field(None, description="Camera azimuth in degrees around the dancer (0 = front, + = dancer's left)")
    elevation: float | None = Field(None, description="Degrees above the target (negative = low angle)")
    zoom: float = Field(1.0, description="Distance multiplier (<1 closer)")
    fov: int | None = Field(None, description="Vertical field of view in degrees")


class ExpressionItem(BaseModel):
    start: float
    end: float
    emotion: Literal["smile", "joy", "sad", "angry", "surprised", "wink"] = "smile"
    weight: float = Field(0.6, ge=0, le=1)
    morph: str | None = Field(None, description="Exact morph name to use instead of the emotion lookup")


class Fixups(BaseModel):
    foot_grounding: bool = Field(True, description="Pin 足ＩＫ to the floor during detected contacts, flat soles, no floor penetration")
    clamp_limbs: bool = Field(True, description="Keep upper arms out of the torso/skirt, keep feet from crossing")
    physics_substeps: bool = Field(True, description="Raise rigid-body substeps (>=20) and solver iterations (>=40)")
    physics_warmup: bool = Field(True, description="2 s pre-roll from rest pose so hair/skirt settle before frame 0")
    inflate_colliders: bool = Field(True, description="Enlarge bone-following (body) colliders by 12% against clipping")


def _dump(x):
    return json.loads(json.dumps(x, default=str))


async def _thread(fn, *a, **k):
    return await anyio.to_thread.run_sync(lambda: fn(*a, **k))


@mcp.tool(description="Check the headless backend: finds Blender (or ODORU_BLENDER), installs MMD Tools (GPL-3, "
                      "downloaded from extensions.blender.org, sha256-pinned) into odoru's own Blender user dir "
                      "(~/.cache/odoru/blender-user, your Blender config is untouched) and renders a 64px test frame "
                      "with the given engine. Run once before the first render; takes ~10-60 s.")
async def setup_backend(engine: Literal["eevee", "workbench", "cycles"] = "eevee") -> dict:
    from . import blender

    return await _thread(blender.probe, engine)


@mcp.tool(description="Read a PMX model: standard MMD bones found/missing (センター, 上半身2, 足ＩＫ ...), lip-sync morphs "
                      "(あいうえお/まばたき), rigid bodies/joints, height, and a summary of terms-of-use clauses found in the "
                      "bundled readme files and the PMX comment. Fast (<1 s).")
async def inspect_model(model_path: Path_) -> dict:
    return _dump(await _thread(api.inspect_model, model_path))


@mcp.tool(description="Find the model's readme/terms files next to the .pmx (any encoding incl. Shift-JIS/GBK) plus the "
                      "PMX comment and quote every clause mentioning AI use, redistribution, video use, content limits, "
                      "credit, modification or commercial use. Keyword match + verbatim quotes only, no legal judgement: "
                      "show the quotes to the user before rendering anything public.")
async def check_model_terms(model_path: Path_) -> dict:
    return _dump(await _thread(api.check_model_terms, model_path))


@mcp.tool(description="Analyze a song (any format ffmpeg reads): bpm, beat times, downbeats (4/4), sections with "
                      "relative energy + labels (intro/verse/chorus/break/outro), and drops. Full beat lists are written "
                      "to out_json; the reply is a summary. ~5-30 s.")
async def analyze_song(song_path: Path_, start: float = 0.0, duration: float | None = None,
                       out_json: str | None = None) -> dict:
    from .audio import summary

    a = await _thread(api.analyze_song, song_path, start, duration, out_json)
    s = summary(a)
    s["json"] = a.get("json")
    return _dump(s)


@mcp.tool(description="List the procedural dance moves (name, energy tier, beats per cycle, styles, description) to "
                      "build a `choreography` for generate_dance/run_pipeline.")
async def list_dance_moves() -> dict:
    return {k: {"tier": m.tier, "cycle_beats": m.cycle, "styles": list(m.styles), "description": m.description}
            for k, m in MOVES.items()}


@mcp.tool(description="Song -> lipsync.vmd: vocal separation (Demucs if installed, else a DSP centre/harmonic "
                      "fallback), LPC formant vowel tracking -> あ/い/う/え/お morph weights, まばたき blinks every "
                      "2.5-5.5 s, and expression morphs (default: light smile on chorus sections). Pass model_path to "
                      "use the model's actual morph names. If you have the a cappella/vocal stem, pass vocals_path "
                      "(best quality, skips separation).")
async def make_lipsync_vmd(song_path: Path_, out_vmd: Path_, model_path: str | None = None,
                           vocal_separation: Literal["auto", "demucs", "dsp", "none"] = "auto",
                           mouth_gain: Annotated[float, Field(ge=0.2, le=2.0)] = 1.0, blink: bool = True,
                           expressions: list[ExpressionItem] | None = None, seed: int = 0, start: float = 0.0,
                           duration: float | None = None, vocals_path: str | None = None) -> dict:
    from .lipsync import make_lipsync

    morphs, name, sections = None, "", None
    if model_path:
        m, _ = api.load_model(model_path)
        morphs, name = m.morph_names(), m.name
    if expressions is None:
        sections = (await _thread(api.analyze_song, song_path, start, duration))["sections"]
    return _dump(await _thread(make_lipsync, song_path, out_vmd, morphs, vocal_separation, mouth_gain, blink, seed,
                               start, duration, [e.model_dump() for e in expressions] if expressions else None,
                               sections, 30.0, name, vocals_path))


@mcp.tool(description="Song + model -> dance.vmd. engine='procedural' (default, no GPU): beat-synced move library "
                      "planned from sections/drops (style, energy, seed) or from your `choreography`. engine='smpl': "
                      "retarget an SMPL motion file you produced with a music-to-dance model (e.g. EDGE output .pkl "
                      "with smpl_poses/smpl_trans) onto the model. Both go through SMPL->MMD retargeting (T->A pose, "
                      "bone lengths, foot IK keys) and the motion fix-ups. Returns the move plan.")
async def generate_dance(song_path: Path_, model_path: Path_, out_vmd: Path_,
                         engine: Literal["procedural", "smpl"] = "procedural",
                         style: Literal["cute", "cool", "energetic"] = "cute",
                         energy: Annotated[float, Field(ge=0, le=1)] = 0.6, seed: int = 0,
                         choreography: list[ChoreoItem] | None = None, smpl_motion: str | None = None,
                         smpl_fps: float | None = None, smpl_up_axis: Literal["y", "z"] = "y",
                         fixups: Fixups | None = None, start: float = 0.0, duration: float | None = None) -> dict:
    return _dump(await _thread(api.generate_dance, song_path, model_path, out_vmd, engine, style, energy, seed,
                               [c.model_dump() for c in choreography] if choreography else None, smpl_motion, smpl_fps,
                               smpl_up_axis, fixups.model_dump() if fixups else None, start, duration))


@mcp.tool(description="Dance + song -> camera.vmd (standard MMD camera motion). Rule-based director: shots cut on "
                      "downbeats, wide/full/medium/close framing that tracks 頭/上半身 from the dance, orbits and "
                      "dolly moves, a punch-in cut on every drop, closer shots while vocals are active (pass "
                      "lipsync_vmd). Or pass your own `shots`. aspect '9:16' (shorts) or '16:9'.")
async def make_camera_vmd(song_path: Path_, model_path: Path_, dance_vmd: Path_, out_vmd: Path_,
                          aspect: Literal["9:16", "16:9", "1:1"] = "9:16",
                          style: Literal["dynamic", "calm"] = "dynamic", seed: int = 0,
                          shots: list[ShotItem] | None = None, lipsync_vmd: str | None = None, start: float = 0.0,
                          duration: float | None = None) -> dict:
    return _dump(await _thread(api.make_camera_vmd, song_path, model_path, dance_vmd, out_vmd, aspect, style, seed, 30,
                               [s.model_dump(exclude_none=True) for s in shots] if shots else None, lipsync_vmd, start,
                               duration))


def _thumb(png: str, width: int = 480) -> Image:
    with tempfile.TemporaryDirectory(prefix="odoru_thumb_") as td:
        out = Path(td) / "thumb.jpg"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", png, "-vf", f"scale={width}:-2", "-q:v", "4", str(out)],
                       check=True)
        return Image(data=out.read_bytes(), format="jpeg")


@mcp.tool(description="Render a few still frames (blocking, ~20-90 s) to check dance, lip sync, camera and physics "
                      "before a full render. Returns the frames as images plus their PNG paths. Physics is simulated "
                      "from the start up to the latest requested time.", structured_output=False)
async def render_preview(model_path: Path_, song_path: Path_, times: list[float], out_prefix: Path_,
                         dance_vmd: str | None = None, lipsync_vmd: str | None = None, camera_vmd: str | None = None,
                         resolution: Literal["shorts", "landscape", "square"] = "shorts",
                         scale_percent: Annotated[int, Field(ge=10, le=100)] = 40, look: Literal["toon", "mmd"] = "toon",
                         palette: Literal["dusk", "night"] = "dusk", physics: bool = True, fixups: Fixups | None = None,
                         start: float = 0.0, duration: float | None = None, stage_path: str | None = None) -> list:
    r = await _thread(api.render_video, model_path, song_path, out_prefix + ".mp4", dance_vmd, lipsync_vmd, camera_vmd,
                      stage_path, resolution, scale_percent, look, palette, "eevee", "draft",
                      fixups.model_dump() if fixups else None, start, duration, physics, True, True, False, times)
    out: list[Any] = [json.dumps({"previews": r["previews"], "resolution": r["resolution"], "seconds": r["seconds"]})]
    for p in r["previews"]:
        out.append(_thumb(p))
    return out


@mcp.tool(description="Start a background render (returns job_id at once; poll job_status). Imports the PMX (+ optional "
                      "stage .pmx/.glb/.obj/.fbx) with MMD Tools in headless Blender, applies the fix-up presets, "
                      "bakes rigid-body physics, renders EEVEE toon look (cel shading, outlines, bloom, ray-traced floor "
                      "reflections, beat-pulsing dusk stage) and muxes the original song into an H.264 MP4. "
                      "resolution 'shorts' = 1080x1920, 'landscape' = 1920x1080. A 3-minute song takes tens of minutes.")
async def render_video(model_path: Path_, song_path: Path_, out_mp4: Path_, dance_vmd: str | None = None,
                       lipsync_vmd: str | None = None, camera_vmd: str | None = None, stage_path: str | None = None,
                       resolution: Literal["shorts", "landscape", "square"] = "shorts",
                       scale_percent: Annotated[int, Field(ge=10, le=100)] = 100,
                       look: Literal["toon", "mmd"] = "toon", palette: Literal["dusk", "night"] = "dusk",
                       engine: Literal["eevee", "workbench", "cycles"] = "eevee",
                       quality: Literal["draft", "standard", "high"] = "standard", fixups: Fixups | None = None,
                       physics: bool = True, start: float = 0.0, duration: float | None = None) -> dict:
    params = dict(model=model_path, song=song_path, out_mp4=out_mp4, dance_vmd=dance_vmd, lipsync_vmd=lipsync_vmd,
                  camera_vmd=camera_vmd, stage=stage_path, resolution=resolution, scale_percent=scale_percent,
                  look=look, palette=palette, engine=engine, quality=quality,
                  fixups=fixups.model_dump() if fixups else None, physics=physics, start=start, duration=duration)
    job = JOBS.submit("render_video", api.render_video, params)
    return {"job_id": job.id, "state": job.state, "hint": "poll job_status(job_id)"}


@mcp.tool(description="One shot, background job: song + model -> out_dir/{analysis.json, dance.vmd, lipsync.vmd, "
                      "camera.vmd, video.mp4}. The three VMDs are standard MMD files usable in MMD/MMM/other players. "
                      "Set render=false to only make the VMDs (fast). Poll job_status(job_id). Check the model's terms "
                      "(inspect_model / check_model_terms) first. render_engine: 'eevee' (toon look, default); use "
                      "'cycles' or 'workbench' if setup_backend reports that EEVEE does not work on this machine.")
async def run_pipeline(song_path: Path_, model_path: Path_, out_dir: Path_,
                       style: Literal["cute", "cool", "energetic"] = "cute",
                       energy: Annotated[float, Field(ge=0, le=1)] = 0.6, seed: int = 0,
                       engine: Literal["procedural", "smpl"] = "procedural", smpl_motion: str | None = None,
                       choreography: list[ChoreoItem] | None = None, shots: list[ShotItem] | None = None,
                       expressions: list[ExpressionItem] | None = None,
                       vocal_separation: Literal["auto", "demucs", "dsp", "none"] = "auto",
                       camera_style: Literal["dynamic", "calm"] = "dynamic",
                       resolution: Literal["shorts", "landscape", "square"] = "shorts",
                       scale_percent: Annotated[int, Field(ge=10, le=100)] = 100,
                       look: Literal["toon", "mmd"] = "toon", palette: Literal["dusk", "night"] = "dusk",
                       render_engine: Literal["eevee", "workbench", "cycles"] = "eevee",
                       quality: Literal["draft", "standard", "high"] = "standard", fixups: Fixups | None = None,
                       start: float = 0.0, duration: float | None = None, stage_path: str | None = None,
                       vocals_path: str | None = None, render: bool = True) -> dict:
    params = dict(song=song_path, model=model_path, out_dir=out_dir, style=style, energy=energy, seed=seed,
                  engine=engine, smpl_motion=smpl_motion,
                  choreography=[c.model_dump() for c in choreography] if choreography else None,
                  shots=[s.model_dump(exclude_none=True) for s in shots] if shots else None,
                  expressions=[e.model_dump() for e in expressions] if expressions else None,
                  vocal_separation=vocal_separation, camera_style=camera_style, resolution=resolution,
                  scale_percent=scale_percent, look=look, palette=palette, render_engine=render_engine,
                  quality=quality, fixups=fixups.model_dump() if fixups else None, start=start, duration=duration,
                  stage=stage_path,
                  vocals_path=vocals_path, render=render)
    job = JOBS.submit("run_pipeline", api.run_pipeline, params)
    return {"job_id": job.id, "state": job.state, "hint": "poll job_status(job_id)"}


@mcp.tool(description="Progress of a background job: state (queued/running/done/failed), stage, progress 0..1, ETA, "
                      "log tail, and the result (output paths + metadata) when done. Without job_id: list all jobs.")
async def job_status(job_id: str | None = None, log_lines: Annotated[int, Field(ge=0, le=60)] = 12) -> dict:
    if not job_id:
        return {"jobs": JOBS.list()}
    j = JOBS.get(job_id)
    if j is None:
        return {"error": f"unknown job_id {job_id}", "jobs": JOBS.list()}
    return _dump(j.view(log_lines))


def main() -> None:
    mcp.run("stdio")


if __name__ == "__main__":
    main()
