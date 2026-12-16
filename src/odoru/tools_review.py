"""MCP tool `review_take`: render-free QA of a take (framing, cuts, feet, mouth, beats) + one storyboard image.

Wire it into a server with ``register(mcp, jobs)``; it runs in the request (about a second), so `jobs` is unused.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any, Literal

import anyio
from pydantic import BaseModel, Field

from mcp.server.mcpserver import Image
from mcp.server.mcpserver.exceptions import ToolError

from .errors import to_tool_error

DESCRIPTION = (
    "Check a take WITHOUT rendering (1.3 s for the 12.5 s demo take incl. song analysis, no Blender): forward kinematics of "
    "dance_vmd on the model plus the exact MMD camera projection of camera_vmd. Returns per-shot JSON and ONE "
    "storyboard PNG (a panel per shot at its worst frame: green dots = promised body points in frame, red arrows = "
    "lost; below it a timeline of beats, cuts, planted feet and mouth vs. vocals).\n"
    "Each shot type promises body points: wide/full/low_hero/high = head-top and both toe tips; medium = head-top, "
    "hips and any hand raised above its shoulder; close = the face; fancam = the whole body incl. hands. A shot "
    "passes when all its promised points are in frame in >= 95 % of frames (medium 90 %, fancam 98 %); toes do not "
    "count while the camera is under the floor. A cut must land within 50 ms of a tracked beat (errors to the nearest "
    "downbeat and, with grid_bpm, to the true grid are reported too). The JSON also has DanceCamera3D bone "
    "visibility and Dancer Missing Rate, joints sitting on a frame edge, planted-foot skate and floor penetration "
    "from 足ＩＫ/つま先ＩＫ, EDGE's PFC, mouth-open %% during instrumental frames (needs lipsync_vmd + "
    "vocals_path), Bailando BAS with half-beat-shifted and random controls, `issues` with fixes, and `verdict` "
    "per area (camera, feet, mouth). Use it after make_camera_vmd / run_pipeline(render=false) and before a long "
    "render_video."
).replace("%%", "%")


class ShotRef(BaseModel):
    start_s: float = Field(description="Shot start in seconds (as returned by make_camera_vmd's `shots`)")
    end_s: float = Field(description="Shot end in seconds")
    shot: str = Field(description="Shot type: wide, full, medium, close, low_hero, high or fancam")


def _need(path: str | None, what: str, suffixes: tuple[str, ...] | None = None) -> Path | None:
    if path is None:
        return None
    p = Path(path).expanduser()
    if not p.is_file():
        raise ToolError(f"{what} not found: {p}")
    if suffixes and p.suffix.lower() not in suffixes:
        raise ToolError(f"{what} must be a {'/'.join(suffixes)} file, got {p.name}\nFix: pass the "
                        f"{'/'.join(suffixes)} file for {what} (check that the arguments are not swapped).")
    return p


def _review(**kw) -> dict:
    from . import review

    return review.review_take(**kw)


def register(mcp, jobs=None) -> None:  # noqa: ARG001  (jobs: same signature as the other tool modules)
    @mcp.tool(description=DESCRIPTION, structured_output=False)
    async def review_take(
        song_path: Annotated[str, Field(description="Song the take is cut to (any format ffmpeg reads)")],
        model_path: Annotated[str, Field(description="The .pmx model the dance is for")],
        dance_vmd: Annotated[str, Field(description="dance.vmd (bone motion)")],
        camera_vmd: Annotated[str, Field(description="camera.vmd to check")],
        out_png: Annotated[str | None, Field(description="Where to write the storyboard PNG (default: next to "
                                                         "camera_vmd as <name>_review.png)")] = None,
        aspect: Literal["9:16", "16:9", "1:1"] = "9:16",
        lipsync_vmd: Annotated[str | None, Field(description="lipsync.vmd, for the mouth check")] = None,
        vocals_path: Annotated[str | None, Field(description="Vocal stem; with lipsync_vmd it scores mouth-open "
                                                             "during instrumental frames")] = None,
        shots: Annotated[list[ShotRef] | None, Field(description="Shot list from make_camera_vmd/run_pipeline "
                                                                  "(declared shot types). Without it each shot's "
                                                                  "type is inferred from its frame size.")] = None,
        start: float = 0.0, duration: float | None = None,
        grid_bpm: Annotated[float | None, Field(description="If the true tempo is known (click track, DAW "
                                                            "project), score cuts and beats against that exact "
                                                            "grid too")] = None,
        grid_offset_s: Annotated[float, Field(description="Song time (s) of a bar-1 downbeat of that grid")] = 0.0,
        smpl_motion_path: Annotated[str | None, Field(description="SMPL motion the dance was retargeted from "
                                                                  "(engine='smpl'), for EDGE's PFC")] = None,
        dance_style: Annotated[Literal["cute", "cool", "energetic"] | None,
                               Field(description="If dance_vmd came from the procedural engine, its style; with "
                                                 "dance_seed/dance_energy PFC is computed on the regenerated "
                                                 "SMPL-layout motion")] = None,
        dance_seed: int = 0, dance_energy: Annotated[float, Field(ge=0, le=1)] = 0.6,
    ) -> list:
        song = _need(song_path, "song_path")
        model = _need(model_path, "model_path", (".pmx",))
        dance = _need(dance_vmd, "dance_vmd", (".vmd",))
        cam = _need(camera_vmd, "camera_vmd", (".vmd",))
        lip = _need(lipsync_vmd, "lipsync_vmd", (".vmd",))
        voc = _need(vocals_path, "vocals_path")
        sm = _need(smpl_motion_path, "smpl_motion_path", (".pkl", ".npz"))
        png = Path(out_png).expanduser() if out_png else cam.with_name(cam.stem + "_review.png")
        asp = {"9:16": 9 / 16, "16:9": 16 / 9, "1:1": 1.0}[aspect]
        proc = {"style": dance_style, "seed": dance_seed, "energy": dance_energy} if dance_style else None
        try:
            rep = await anyio.to_thread.run_sync(lambda: _review(
                song=song, model=model, dance_vmd=dance, camera_vmd=cam, out_png=png, aspect=asp, lipsync_vmd=lip,
                vocals=voc, shots=[s.model_dump() for s in shots] if shots else None, start=start, duration=duration,
                grid_bpm=grid_bpm, grid_offset_s=grid_offset_s, smpl_motion=sm, procedural=proc))
        except ValueError as e:  # not a VMD, no camera keys, missing standard bones, audio shorter than 1 s ...
            raise to_tool_error(e, "review_take") from e  # cause + 'Fix:' line, like every other tool
        out: list[Any] = [json.dumps(rep, ensure_ascii=False, default=str)]
        out.append(Image(data=Path(rep["storyboard_png"]).read_bytes(), format="png"))
        return out


__all__ = ["register", "DESCRIPTION"]
