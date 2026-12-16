"""Synchronous checks keyed on parameter names, run before a tool body and so before a background job is queued:
a wrong path, a .pmd, a missing smpl_motion, a missing ffmpeg or an old Blender fails in the same call, with the
cause and the fix, instead of a job that reports 'running' and fails later.

Rules (any tool, including tools registered later through register(mcp, jobs)):
- parameters named *_path or *_vmd, and smpl_motion, are inputs and must exist (out_* parameters are outputs);
- model inputs must be PMX files (magic bytes), with specific messages for .pmd, archives and glTF/VRM;
- engine='smpl' needs smpl_motion;
- a song input needs ffmpeg; render paths need ffmpeg and Blender >= 4.2;
- background jobs that read the model (run_pipeline, render_video) parse it first (cached for the job), and
  run_pipeline checks the MMD standard bones the dance needs."""

from __future__ import annotations

import difflib
import os
import shutil
from pathlib import Path

from mcp.server.mcpserver.exceptions import ToolError

from .errors import BONES_HINT, PMD_HINT, SMPL_HINT, ffmpeg_hint

# odoru's own tools whose model_path is an MMD model (tools added by other modules are matched by .pmx/.pmd suffix)
PMX_TOOLS = {"inspect_model", "check_model_terms", "make_lipsync_vmd", "generate_dance", "make_camera_vmd",
             "render_preview", "render_video", "run_pipeline"}
RENDER_TOOLS = {"render_video", "render_preview"}
PARSE_MODEL_TOOLS = {"run_pipeline", "render_video"}  # background jobs: parse now, fail now

_MAGIC = [(b"Pmd", "a PMD model"), (b"PK\x03\x04", "a zip archive"), (b"Rar!", "a RAR archive"),
          (b"7z\xbc\xaf", "a 7z archive"), (b"glTF", "a glTF/VRM file"), (b"Vocaloid Motion", "a VMD motion file")]


def input_params(args: dict) -> list[tuple[str, str]]:
    out = []
    for k, v in args.items():
        if not isinstance(v, str) or not v.strip() or k.startswith("out_"):
            continue
        if k.endswith("_path") or k.endswith("_vmd") or k == "smpl_motion":
            out.append((k, v))
    return out


def _resolve(v: str) -> Path:
    p = Path(v).expanduser()
    return p if p.is_absolute() else Path.cwd() / p


def missing_message(name: str, given: str) -> str:
    p = _resolve(given)
    msg = f"{name} not found: {p}"
    if not Path(given).expanduser().is_absolute():
        msg += f" (relative path {given!r} was resolved against the server's working directory {Path.cwd()})"
    parent = p.parent
    fix = "pass the absolute path of an existing file."
    if parent.is_dir():
        try:
            names = os.listdir(parent)
        except OSError:
            names = []
        close = difflib.get_close_matches(p.name, names, n=3, cutoff=0.55)
        if close:
            fix += " Similar files in that folder: " + ", ".join(str(parent / c) for c in close)
    else:
        fix += f" The folder {parent} does not exist either."
    if p.suffix.lower() == ".pmd":
        fix += " Note: " + PMD_HINT
    return f"{msg}\nFix: {fix}"


def check_model_file(name: str, p: Path) -> None:
    with open(p, "rb") as f:
        head = f.read(16)
    if head[:4] == b"PMX ":
        return
    what = next((w for m, w in _MAGIC if head.startswith(m)), None)
    if p.suffix.lower() == ".pmd" or what == "a PMD model":
        raise ToolError(f"{name} is a PMD model, not PMX: {p}\nFix: {PMD_HINT}")
    if what and "archive" in what:
        fix = "extract it first and pass the .pmx inside (models are usually distributed as archives)."
    elif what == "a glTF/VRM file":
        fix = "this is a VRM/glTF avatar, not an MMD model; odoru's MMD tools need a .pmx (convert, or use a .pmx model)."
    else:
        fix = "pass the .pmx file of an MMD model (PMX 2.0/2.1)."
    raise ToolError(f"{name} is not a PMX file ({what or 'no PMX header'}): {p}\nFix: {fix}")


def require_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        raise ToolError("ffmpeg not found on PATH (needed to decode the song and to encode the video).\n"
                        f"Fix: {ffmpeg_hint()}")


def require_blender(tool: str = "") -> dict:
    from . import blender

    try:
        return blender.require_blender()
    except (blender.BlenderNotFound, blender.BlenderTooOld) as e:
        extra = (" Without Blender, run_pipeline with render=false still writes the three VMDs."
                 if tool == "run_pipeline" else "")
        raise ToolError(str(e) + extra) from e


def needs_blender(tool: str, args: dict) -> bool:
    if tool in RENDER_TOOLS or tool == "setup_backend":
        return True
    if tool == "run_pipeline":
        return bool(args.get("render", True))
    return False


def check(tool: str, args: dict) -> None:
    """Raise ToolError (cause + Fix) for the first problem found; return None if the call may proceed."""
    inputs = input_params(args)
    for name, val in inputs:
        p = _resolve(val)
        if not p.exists():
            raise ToolError(missing_message(name, val))
        if p.is_dir():
            raise ToolError(f"{name} is a folder, not a file: {p}\nFix: pass the file inside it.")
    for name, val in inputs:
        p = _resolve(val)
        if (name == "model_path" and tool in PMX_TOOLS) or p.suffix.lower() in (".pmx", ".pmd"):
            check_model_file(name, p)
    if args.get("engine") == "smpl" and "smpl_motion" in args and not args.get("smpl_motion"):
        raise ToolError(f"engine='smpl' needs smpl_motion.\nFix: {SMPL_HINT}")
    if any(n == "song_path" for n, _ in inputs) or tool in RENDER_TOOLS:
        require_ffmpeg()
    if needs_blender(tool, args):
        require_ffmpeg()
        require_blender(tool)
    if tool in PARSE_MODEL_TOOLS and args.get("model_path"):
        from . import api

        mp = str(_resolve(args["model_path"]))
        try:
            _, rig = api.load_model(mp)  # cached by path + mtime: the job reuses it
        except Exception as e:  # noqa: BLE001
            raise ToolError(f"could not read the PMX model {mp} ({type(e).__name__}: {e}).\nFix: the file may be "
                            "truncated or a PMX variant odoru cannot read; re-save it from PMXEditor and retry.") from e
        missing = rig.missing_required()
        if tool == "run_pipeline" and missing:
            raise ToolError(f"model lacks required MMD standard bones: {missing}\nFix: {BONES_HINT}")


__all__ = ["check", "input_params", "missing_message", "check_model_file", "require_ffmpeg", "require_blender",
           "needs_blender", "PMX_TOOLS", "RENDER_TOOLS"]
