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

from . import api, preflight
from .dance.procedural import MOVES
from .errors import wrap_tool
from .jobs import JobManager

INSTRUCTIONS = """odoru turns a song + an MMD model (.pmx) into three standard VMD files (dance, lip sync,
camera) and renders an MMD-style video headless in Blender with MMD Tools.
Typical flow: inspect_model (check bones + the modeler's terms: many JP/CN models forbid AI-related use; show
the quoted clauses to the user before rendering) -> analyze_song -> run_pipeline (one shot, background job) ->
job_status until done. Or step by step: generate_dance / make_lipsync_vmd / make_camera_vmd -> render_preview
(look at frames) -> render_video (background job). You are the choreographer and director: pass `choreography`,
`shots` and `expressions` built from analyze_song's sections/drops when you have an idea; otherwise rules decide.
All paths are local absolute paths. Times are seconds from the start of the (optionally trimmed) song.
First time, or a new model/song: render a draft first (quality='draft', scale_percent=20-25, duration=4) before the
full take. No model or song yet? make_demo_assets writes a CC0 mannequin + song (see the try_odoru prompt).
Errors come back as the cause plus a 'Fix:' line: follow it or show it to the user."""


class OdoruServer(MCPServer):
    """MCPServer whose tools all go through errors.wrap_tool (preflight + readable errors), including tools that
    other modules add later with register(mcp, jobs) -> mcp.tool(...)."""

    def add_tool(self, fn, name=None, *args, **kwargs):
        return super().add_tool(wrap_tool(fn, name or fn.__name__, preflight.check), name, *args, **kwargs)


mcp = OdoruServer("odoru", instructions=INSTRUCTIONS)
JOBS = JobManager(max_parallel=1)
Dir_ = Annotated[str, Field(description="Absolute local folder (created if missing)")]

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
    clamp_limbs: bool = Field(True, description="Keep upper arms >= 12 deg away from the torso and push a foot in "
                                                "the air back when the feet cross (planted feet are not moved)")
    physics_substeps: bool = Field(True, description="Raise rigid-body substeps (>=20) and solver iterations (>=40)")
    physics_warmup: bool = Field(True, description="2 s pre-roll from rest pose so hair/skirt settle before frame 0")
    inflate_colliders: bool = Field(True, description="Enlarge bone-following (body) colliders by 12% against clipping")


def _dump(x):
    return json.loads(json.dumps(x, default=str))


async def _thread(fn, *a, **k):
    return await anyio.to_thread.run_sync(lambda: fn(*a, **k))


@mcp.tool(description="Check the headless backend: finds Blender >= 4.2 (ODORU_BLENDER, PATH, standard locations, "
                      "then odoru's portable copy), installs MMD Tools (GPL-3, downloaded from extensions.blender.org, "
                      "sha256-pinned) into odoru's own Blender user dir (~/.cache/odoru/blender-user, your Blender "
                      "config is untouched) and renders a 64px test frame with the given engine. Run once before the "
                      "first render; takes ~10-60 s. If Blender is missing or too old (Ubuntu's apt Blender is "
                      "3.0.1/4.0.2), the error says so; on Linux x64 call download_blender next.")
async def setup_backend(engine: Literal["eevee", "workbench", "cycles"] = "eevee") -> dict:
    from . import blender

    return await _thread(blender.setup, engine)


@mcp.tool(description="Linux x64: download odoru's portable Blender (the official 4.5.18 LTS tarball from "
                      "download.blender.org, ~378 MB, sha256-pinned and cross-checked against the published .sha256) "
                      "into ~/.cache/odoru/blender, then run the setup_backend probe with it. Background job: returns "
                      "job_id at once; poll job_status every ~15 s (about 2 min on a fast connection). Use it when "
                      "setup_backend reports Blender missing or too old. A Blender >= 4.2 found on PATH or in "
                      "ODORU_BLENDER still takes precedence. macOS/Windows: nothing is downloaded; the reply gives the "
                      "official download page.")
async def download_blender(engine: Literal["eevee", "workbench", "cycles"] = "eevee") -> dict:
    from . import blender

    if not _linux_x64():  # nothing is downloaded there: the reply names the official download page
        return await _thread(blender.download_blender)
    job = JOBS.submit("download_blender", _setup_job, {"engine": engine})
    return {"job_id": job.id, "state": job.state,
            "hint": "downloading ~378 MB (skipped if already installed), then probing; poll job_status(job_id) "
                    "every ~15 s"}


def _linux_x64() -> bool:
    import platform

    return platform.system() == "Linux" and platform.machine().lower() in ("x86_64", "amd64")


def _setup_job(engine: str, progress) -> dict:
    from . import blender

    r = blender.setup(engine, download=True, progress=progress)
    if not r.get("ok"):
        raise RuntimeError(r.get("error") or "setup failed")
    return r


@mcp.tool(description="Write odoru's own CC0 demo inputs into out_dir: a rigged mannequin .pmx (MMD standard bones, "
                      "あいうえお/まばたき morphs, 28 rigid bodies), a 15.5 s 128 BPM synth-pop song and its vocal stem. "
                      "Use them to try odoru before using your own model and song; `next` is a draft run_pipeline call "
                      "to start with. ~1 s.")
async def make_demo_assets(out_dir: Dir_) -> dict:
    from .demo_assets import BPM, make_mannequin, make_song

    d = Path(out_dir).expanduser().resolve()

    def build():
        model = make_mannequin(d / "mannequin" / "odoru_mannequin.pmx")
        song = make_song(d / "odoru_demo_song.wav", d / "odoru_demo_vocals.wav")
        return model, song

    model, song = await _thread(build)
    vocals = d / "odoru_demo_vocals.wav"
    return {"model_path": str(model), "song_path": str(song), "vocals_path": str(vocals), "bpm": BPM,
            "license": "CC0 1.0 (generated by odoru's code)",
            "next": {"tool": "run_pipeline", "arguments": {
                "song_path": str(song), "model_path": str(model), "out_dir": str(d / "draft"),
                "vocals_path": str(vocals), "start": 7.0, "duration": 4.0, "quality": "draft", "scale_percent": 20}}}


@mcp.prompt(name="try_odoru", description="First run: CC0 demo assets -> backend check -> 4 s draft render -> full "
                                          "12.5 s take (the README demo). Optional out_dir.")
def try_odoru(out_dir: str = "") -> str:
    d = out_dir or str(Path.home() / "odoru-demo")
    return f"""Let's try odoru end to end with its own CC0 demo assets. Steps:
1. Call make_demo_assets(out_dir="{d}"). It returns model_path, song_path, vocals_path and a ready `next` call.
2. Call setup_backend(). If it says Blender is missing or too old and this is Linux x64, call
   download_blender() and poll job_status(job_id) until done; on macOS/Windows tell me the download link from
   its 'Fix:' line and stop.
3. Draft first: call the `next` run_pipeline from step 1 (start=7, duration=4, quality='draft', scale_percent=20),
   then poll job_status every ~10 s and give me the video path when it is done.
4. If the draft worked, render the README demo: run_pipeline with the same song/model/vocals, start=3,
   duration=12.5, resolution='shorts', quality='standard', out_dir="{d}/full". Report the video path and the
   three VMD paths.
If any call fails, read its 'Fix:' line and either follow it or show it to me."""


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


@mcp.tool(description="Song + model -> dance.vmd. engine='procedural' (default, no GPU, ~1 s): 14 hand-written "
                      "moves planned in bars from the song's beats, sections and drops (style, energy, seed) or from "
                      "your `choreography`, with the motion eased into every beat. engine='smpl': retarget an SMPL "
                      "motion file (mocap such as AIST++, or a music-to-dance model's output such as EDGE: .pkl/.npz "
                      "with smpl_poses + smpl_trans) onto the model; pass smpl_fps when the file has no fps key "
                      "(AIST++ is 60). Both go through SMPL->MMD retargeting (T->A pose, bone lengths, foot IK keys) "
                      "and the motion fix-ups. Returns the move plan.")
async def generate_dance(song_path: Path_, model_path: Path_, out_vmd: Path_,
                         engine: Literal["procedural", "smpl"] = "procedural",
                         style: Literal["cute", "cool", "energetic"] = "cute",
                         energy: Annotated[float, Field(ge=0, le=1)] = 0.6, seed: int = 0,
                         choreography: list[ChoreoItem] | None = None, smpl_motion: str | None = None,
                         smpl_fps: float | None = None, smpl_up_axis: Literal["y", "z"] = "y",
                         fixups: Fixups | None = None, start: float = 0.0, duration: float | None = None) -> dict:
    return _dump(await _thread(api.generate_dance, song_path, model_path, out_vmd, engine, style, energy, seed,
                               [c.model_dump() for c in choreography] if choreography else None, smpl_motion, smpl_fps,
                               smpl_up_axis, fixups.model_dump(exclude_unset=True) if fixups else None, start,
                               duration))


@mcp.tool(description="Dance + song -> camera.vmd (standard MMD camera motion). style 'dynamic'/'calm': rule-based "
                      "MV director, shots cut on downbeats, a punch-in cut on every drop, closer shots while vocals "
                      "are active (pass lipsync_vmd); each shot is solved from the dance's forward kinematics so the "
                      "body points it promises stay in frame (full-body shots: head-top and both toes) and the camera "
                      "stays above the floor. style 'fancam': one uncut 직캠 take that keeps the whole body incl. "
                      "hands in frame. Or pass your own `shots`. Returns each shot with its measured in-frame %. "
                      "aspect '9:16' (shorts), '16:9' or '1:1'. Check the result with review_take.")
async def make_camera_vmd(song_path: Path_, model_path: Path_, dance_vmd: Path_, out_vmd: Path_,
                          aspect: Literal["9:16", "16:9", "1:1"] = "9:16",
                          style: Literal["dynamic", "calm", "fancam"] = "dynamic", seed: int = 0,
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
                      "from the start up to the latest requested time. engine: 'eevee' (toon look, default); "
                      "'workbench' (plain viewport colours, enough to check poses and framing) or 'cycles' if "
                      "setup_backend reports that EEVEE does not work on this machine.", structured_output=False)
async def render_preview(model_path: Path_, song_path: Path_, times: list[float], out_prefix: Path_,
                         dance_vmd: str | None = None, lipsync_vmd: str | None = None, camera_vmd: str | None = None,
                         resolution: Literal["shorts", "landscape", "square"] = "shorts",
                         scale_percent: Annotated[int, Field(ge=10, le=100)] = 40, look: Literal["toon", "mmd"] = "toon",
                         palette: Literal["dusk", "night"] = "dusk", physics: bool = True, fixups: Fixups | None = None,
                         start: float = 0.0, duration: float | None = None, stage_path: str | None = None,
                         engine: Literal["eevee", "workbench", "cycles"] = "eevee") -> list:
    r = await _thread(api.render_video, model_path, song_path, out_prefix + ".mp4", dance_vmd, lipsync_vmd, camera_vmd,
                      stage_path, resolution, scale_percent, look, palette, engine, "draft",
                      fixups.model_dump(exclude_unset=True) if fixups else None, start, duration, physics, True,
                      True, False, times)
    out: list[Any] = [json.dumps({"previews": r["previews"], "resolution": r["resolution"], "seconds": r["seconds"]})]
    for p in r["previews"]:
        out.append(_thumb(p))
    return out


@mcp.tool(description="Start a background render (returns job_id at once; poll job_status). Imports the PMX (+ optional "
                      "stage .pmx/.glb/.obj/.fbx) with MMD Tools in headless Blender. Your dance_vmd passes through "
                      "unchanged apart from a 2 s pre-roll shift (Bezier curves, IK/show keys and morphs kept); motion "
                      "fix-ups run only if fixups sets foot_grounding or clamp_limbs to true, which resamples the dance "
                      "(lossy). Applies the physics fix-ups, bakes rigid-body physics, renders EEVEE toon look (cel shading, outlines, bloom, ray-traced floor "
                      "reflections, beat-pulsing dusk stage) and muxes the original song into an H.264 MP4. "
                      "resolution 'shorts' = 1080x1920, 'landscape' = 1920x1080. A 3-minute song takes tens of minutes: "
                      "render a draft first (quality='draft', scale_percent=20-25, duration=4) to check the setup.")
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
                  fixups=fixups.model_dump(exclude_unset=True) if fixups else None, physics=physics, start=start,
                  duration=duration)
    job = JOBS.submit("render_video", api.render_video, params)
    return {"job_id": job.id, "state": job.state, "hint": "poll job_status(job_id)"}


@mcp.tool(description="One shot, background job: song + model -> out_dir/{analysis.json, dance.vmd, lipsync.vmd, "
                      "camera.vmd, video.mp4}. The three VMDs are standard VMD files (tested in Blender MMD Tools). "
                      "camera_style 'fancam' = one uncut take instead of MV cuts. "
                      "Set render=false to only make the VMDs (fast). Poll job_status(job_id). Check the model's terms "
                      "(inspect_model / check_model_terms) first. render_engine: 'eevee' (toon look, default); use "
                      "'cycles' or 'workbench' if setup_backend reports that EEVEE does not work on this machine. "
                      "First run with a new model, song or machine: do a draft pass first (quality='draft', "
                      "scale_percent=20-25, duration=4, e.g. at the chorus), then the full render.")
async def run_pipeline(song_path: Path_, model_path: Path_, out_dir: Path_,
                       style: Literal["cute", "cool", "energetic"] = "cute",
                       energy: Annotated[float, Field(ge=0, le=1)] = 0.6, seed: int = 0,
                       engine: Literal["procedural", "smpl"] = "procedural", smpl_motion: str | None = None,
                       smpl_fps: Annotated[float | None, Field(description="fps of smpl_motion when the file has no "
                                                                         "fps key (AIST++: 60)")] = None,
                       smpl_up_axis: Literal["y", "z"] = "y",
                       choreography: list[ChoreoItem] | None = None, shots: list[ShotItem] | None = None,
                       expressions: list[ExpressionItem] | None = None,
                       vocal_separation: Literal["auto", "demucs", "dsp", "none"] = "auto",
                       camera_style: Literal["dynamic", "calm", "fancam"] = "dynamic",
                       resolution: Literal["shorts", "landscape", "square"] = "shorts",
                       scale_percent: Annotated[int, Field(ge=10, le=100)] = 100,
                       look: Literal["toon", "mmd"] = "toon", palette: Literal["dusk", "night"] = "dusk",
                       render_engine: Literal["eevee", "workbench", "cycles"] = "eevee",
                       quality: Literal["draft", "standard", "high"] = "standard", fixups: Fixups | None = None,
                       start: float = 0.0, duration: float | None = None, stage_path: str | None = None,
                       vocals_path: str | None = None, render: bool = True) -> dict:
    params = dict(song=song_path, model=model_path, out_dir=out_dir, style=style, energy=energy, seed=seed,
                  engine=engine, smpl_motion=smpl_motion, smpl_fps=smpl_fps, smpl_up_axis=smpl_up_axis,
                  choreography=[c.model_dump() for c in choreography] if choreography else None,
                  shots=[s.model_dump(exclude_none=True) for s in shots] if shots else None,
                  expressions=[e.model_dump() for e in expressions] if expressions else None,
                  vocal_separation=vocal_separation, camera_style=camera_style, resolution=resolution,
                  scale_percent=scale_percent, look=look, palette=palette, render_engine=render_engine,
                  quality=quality, fixups=fixups.model_dump(exclude_unset=True) if fixups else None, start=start,
                  duration=duration,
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


from . import tools_review  # noqa: E402  (registers review_take on the wrapped server)

tools_review.register(mcp, JOBS)


def main() -> None:
    mcp.run("stdio")


if __name__ == "__main__":
    main()
