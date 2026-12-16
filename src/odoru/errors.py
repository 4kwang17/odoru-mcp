"""Errors an LLM (and the person behind it) can act on: the cause plus a fix.

The MCP SDK (mcp 2.x, ``Tool.run``) only forwards the text of a ``ToolError``. Any other exception reaches the
client as the bare ``Error executing tool <name>``, so a missing file, a .pmd model or a missing ffmpeg all look
the same to the model. ``wrap_tool`` is applied to every tool at registration (see ``server.OdoruServer``): it runs
the preflight checks and turns the exceptions odoru raises into a ``ToolError`` that keeps the original text and
adds a ``Fix:`` line."""

from __future__ import annotations

import functools
import inspect
import logging
import platform
import subprocess
from pathlib import Path
from typing import Any, Callable

from mcp.server.mcpserver.exceptions import ToolError
from mcp.shared.exceptions import MCPError

log = logging.getLogger("odoru")
ISSUES_URL = "https://github.com/4kwang17/odoru-mcp/issues"


def os_key() -> str:
    s = platform.system()
    return {"Darwin": "macos", "Windows": "windows"}.get(s, "linux")


FFMPEG_INSTALL = {
    "linux": "sudo apt install ffmpeg   (Fedora: sudo dnf install ffmpeg, Arch: sudo pacman -S ffmpeg)",
    "macos": "brew install ffmpeg",
    "windows": "winget install Gyan.FFmpeg   (then restart the MCP client so it sees the new PATH)",
}


def ffmpeg_hint(os_name: str | None = None) -> str:
    cmd = FFMPEG_INSTALL[os_name or os_key()]
    return (f"install ffmpeg: {cmd}. odoru needs ffmpeg on the PATH of the process that starts the server "
            "(GUI apps such as Claude Desktop may not see your shell PATH: run `odoru doctor` for a config with "
            "absolute paths).")


def blender_hint(os_name: str | None = None) -> str:
    o = os_name or os_key()
    common = "or set ODORU_BLENDER=/path/to/blender if it is installed somewhere odoru does not look."
    if o == "linux":
        return ("on Linux x64 run `odoru setup --download-blender` (or call the download_blender tool): "
                "it fetches the official Blender 4.5 LTS tarball (sha256-pinned, ~378 MB) into ~/.cache/odoru. "
                "Ubuntu's apt package is too old (22.04 ships 3.0.1, 24.04 ships 4.0.2). Alternatives: "
                "`sudo snap install blender --classic`, a tarball from https://www.blender.org/download/ , " + common)
    if o == "macos":
        return ("download Blender 4.5 LTS from https://www.blender.org/download/lts/4-5/ (or `brew install --cask "
                "blender`); /Applications/Blender.app is found automatically, " + common)
    return ("`winget install BlenderFoundation.Blender` or https://www.blender.org/download/lts/4-5/ ; "
            "C:\\Program Files\\Blender Foundation\\* is searched, " + common)


PMD_HINT = ("PMD is the older MikuMikuDance format; odoru reads PMX only. Convert it: open the .pmd in PMXEditor and "
            "save as .pmx, or import it in Blender with MMD Tools and export PMX.")
BONES_HINT = ("call inspect_model to see which roles are missing. odoru needs the MMD standard bones (センター, 下半身, "
              "上半身, 首, 頭, 腕/ひじ/手首, 足/ひざ/足首 on both sides). Add them with PMXEditor's 標準ボーンチェッカー "
              "/ semi-standard bone plugin, or pick a model that has them.")
SMPL_HINT = ("pass smpl_motion=<absolute path to a .pkl/.npz with smpl_poses + smpl_trans> (e.g. EDGE output), "
             "or use engine='procedural' (the default, needs no motion file).")


FILE_HINT = "pass the absolute path of an existing file. Relative paths are resolved against the server's working directory"


def hint_for(exc: BaseException | str) -> str:
    """Fix hint for an exception (or for the 'Type: message' text of a failed job). Matches odoru's own messages
    and exception types, never bare words that could be part of a user's path (a folder named 'blender')."""
    text = exc if isinstance(exc, str) else f"{type(exc).__name__}: {exc}"
    low = text.lower()
    if isinstance(exc, subprocess.CalledProcessError) or text.startswith("CalledProcessError"):
        cmd = exc.cmd if isinstance(exc, subprocess.CalledProcessError) else text
        prog = Path(str(cmd[0] if isinstance(cmd, (list, tuple)) and cmd else cmd)).name
        if "ffmpeg" in prog:
            return ("ffmpeg could not read or write a file: check that the input is a real audio/video file (try "
                    "opening it in a player) and that the output folder is writable.")
        return "a helper program failed; the lines above are its own error output."
    if getattr(exc, "filename", None) in ("ffmpeg", "ffprobe") or "ffmpeg not found" in low:
        return ffmpeg_hint()
    if text.startswith(("BlenderNotFound", "BlenderTooOld", "BlenderBroken")):
        return blender_hint()
    if "blender job failed" in low:
        return ("run setup_backend to check Blender, MMD Tools and the render engine; if EEVEE does not run headless "
                "here, retry with render_engine/engine='cycles' or 'workbench'. The Blender log tail is above.")
    if "mmd tools download" in low or "mmd tools install" in low:
        return ("MMD Tools is downloaded from extensions.blender.org on first use: check the network, or download "
                "add-on-mmd-tools-v4.5.14.zip yourself and set ODORU_MMD_TOOLS_ZIP=/path/to/zip.")
    if "not a pmx file" in low:
        return ("pass the .pmx file of an MMD model (PMX 2.0/2.1). If you have a .zip, extract it first and pass the "
                ".pmx inside; a .pmd must be converted (PMXEditor: open, save as .pmx; or Blender MMD Tools: "
                "import, export PMX).")
    if "has no camera keys" in low:
        return ("pass the camera.vmd that make_camera_vmd or run_pipeline wrote (a dance VMD has bone keys but no "
                "camera keys); check that dance_vmd and camera_vmd are not swapped.")
    if "is not a vmd file" in low:
        return ("pass a MikuMikuDance motion file (.vmd, it starts with 'Vocaloid Motion Data'); this file is "
                "another format, perhaps renamed to .vmd.")
    if "required mmd standard bones" in low or "bones for camera tracking" in low:
        return BONES_HINT
    if "needs smpl_motion" in low:
        return SMPL_HINT
    if "audio shorter than" in low:
        return "use a longer song or a longer duration (at least 1 s of audio after start)."
    if isinstance(exc, PermissionError) or text.startswith("PermissionError"):
        return "pick an output folder you can write to (absolute path), or fix its permissions."
    if isinstance(exc, FileNotFoundError) or text.startswith("FileNotFoundError"):
        pmd = " " + PMD_HINT if ".pmd" in low else ""
        return f"{FILE_HINT} ({Path.cwd()}), not yours.{pmd}"
    return f"if the inputs look right, this is probably an odoru bug: please report it at {ISSUES_URL}."


def describe(exc: BaseException) -> str:
    if isinstance(exc, subprocess.CalledProcessError):
        cmd = exc.cmd if isinstance(exc.cmd, (list, tuple)) else [str(exc.cmd)]
        err = exc.stderr or exc.output or b""
        if isinstance(err, bytes):
            err = err.decode("utf-8", "replace")
        tail = "\n".join(str(err).strip().splitlines()[-8:])
        return f"{Path(str(cmd[0])).name} exited with status {exc.returncode}" + (f":\n{tail}" if tail else "")
    return f"{type(exc).__name__}: {exc}"


def to_tool_error(exc: BaseException, tool: str = "") -> ToolError:
    anticipated = isinstance(exc, (FileNotFoundError, ValueError, RuntimeError, subprocess.CalledProcessError, OSError))
    if not anticipated:  # keep the traceback on the server side for real bugs
        log.exception("odoru tool %s crashed", tool, exc_info=exc)
    text = describe(exc)
    return ToolError(text if "\nFix:" in text else f"{text}\nFix: {hint_for(exc)}")


def wrap_tool(fn: Callable[..., Any], tool: str | None = None,
              preflight: Callable[[str, dict], None] | None = None) -> Callable[..., Any]:
    """Wrap a tool function: preflight (in a worker thread) -> body -> exceptions become ToolError with a fix.
    functools.wraps keeps the name, docstring, annotations and __wrapped__, so the SDK derives the same input
    schema from the original signature; coroutine functions stay coroutine functions."""
    name = tool or fn.__name__
    sig = inspect.signature(fn)

    def args_of(a, k) -> dict:
        b = sig.bind_partial(*a, **k)
        b.apply_defaults()
        return dict(b.arguments)

    if inspect.iscoroutinefunction(fn):
        import anyio

        @functools.wraps(fn)
        async def awrapper(*a, **k):
            try:
                if preflight is not None:
                    params = args_of(a, k)
                    await anyio.to_thread.run_sync(lambda: preflight(name, params))
                return await fn(*a, **k)
            except (ToolError, MCPError):
                raise
            except Exception as e:  # noqa: BLE001
                raise to_tool_error(e, name) from e

        return awrapper

    @functools.wraps(fn)
    def wrapper(*a, **k):
        try:
            if preflight is not None:
                preflight(name, args_of(a, k))
            return fn(*a, **k)
        except (ToolError, MCPError):
            raise
        except Exception as e:  # noqa: BLE001
            raise to_tool_error(e, name) from e

    return wrapper


__all__ = ["ToolError", "wrap_tool", "to_tool_error", "hint_for", "describe", "ffmpeg_hint", "blender_hint",
           "FFMPEG_INSTALL", "PMD_HINT", "BONES_HINT", "SMPL_HINT", "os_key"]
