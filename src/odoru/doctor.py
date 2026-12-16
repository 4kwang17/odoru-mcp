"""`odoru doctor`: what odoru needs on this machine, what is missing and how to fix it, plus MCP client configs
with absolute paths. GUI clients (Claude Desktop, Cursor, VS Code) often start servers without your shell PATH,
which shows up as 'spawn uvx ENOENT' or 'ffmpeg not found'; absolute paths avoid that."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .errors import FFMPEG_INSTALL, blender_hint, os_key

GIT_SPEC = "git+https://github.com/4kwang17/odoru-mcp"
OK, WARN, FAIL, INFO = "ok", "warn", "FAIL", "info"


def _check(name: str, status: str, detail: str, fix: str = "") -> dict:
    return {"check": name, "status": status, "detail": detail, "fix": fix}


def _first_line(cmd: list[str]) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60, encoding="utf-8", errors="replace")
        return next((ln.strip() for ln in (r.stdout or r.stderr).splitlines() if ln.strip()), "")[:120]
    except (OSError, subprocess.SubprocessError) as e:
        return f"could not run: {e}"


def _du(p: Path) -> int:
    total = 0
    for root, _, files in os.walk(p):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total


def check_ffmpeg() -> list[dict]:
    out = []
    for prog, required in (("ffmpeg", True), ("ffprobe", False)):
        exe = shutil.which(prog)
        if exe:
            out.append(_check(prog, OK, f"{_first_line([exe, '-version'])} ({exe})"))
        else:
            out.append(_check(prog, FAIL if required else WARN,
                              f"{prog} not found on PATH" + ("" if required else " (only tests and --render-proof use it)"),
                              f"install ffmpeg: {FFMPEG_INSTALL[os_key()]}"))
    return out


def check_blender() -> list[dict]:
    from . import blender

    loc = blender.locate_blender()
    out = []
    for r in loc["rejected"]:
        out.append(_check("blender (rejected)", WARN, f"Blender {r['version']} at {r['exe']} ({r['source']}) is older "
                          f"than 4.2 and is skipped"))
    for b in loc["broken"]:
        out.append(_check("blender (broken)", WARN, f"{b['exe']} ({b['source']}) does not run: `blender --version` "
                          f"{b['reason']}" + (f" ({b['output']})" if b.get("output") else "") + "; skipped"))
    if loc["env_missing"]:
        out.append(_check("ODORU_BLENDER", WARN, f"ODORU_BLENDER={loc['env_missing']} does not exist; ignored",
                          "fix or unset ODORU_BLENDER"))
    if loc["exe"] is None:
        fix = blender.broken_message(loc["broken"][0]).split("\nFix: ", 1)[1] if loc["broken"] and not loc["rejected"] \
            else blender_hint()
        out.append(_check("blender", FAIL, "no Blender >= 4.2 found (needed to render; the VMD tools work without it)",
                          fix))
        return out
    v = loc["version"]
    if v != "unknown" and tuple(int(x) for x in v.split("."))[:2] < blender.MIN_BLENDER:
        out.append(_check("blender", FAIL, f"Blender {v} at {loc['exe']} ({loc['source']}) is older than 4.2",
                          blender_hint()))
    elif loc["warning"]:
        out.append(_check("blender", WARN, loc["warning"]))
    else:
        out.append(_check("blender", OK, f"Blender {v} at {loc['exe']} (from {loc['source']})"))
    if blender.mmd_tools_installed():
        out.append(_check("mmd_tools", OK, f"MMD Tools {blender.MMD_TOOLS_VERSION} in {blender.user_resources()}"))
    else:
        out.append(_check("mmd_tools", WARN, "MMD Tools not installed yet (downloaded automatically on the first render)",
                          "run `odoru setup` to install it now and probe the render engine"))
    return out


def check_optional() -> list[dict]:
    demucs = importlib.util.find_spec("demucs") is not None
    return [_check("demucs", INFO, f"{'installed' if demucs else 'not installed'} (optional: better vocal separation "
                   "for lip sync on full songs; the DSP fallback or a vocal stem works without it)")]


def check_cache() -> list[dict]:
    from .blender import odoru_home

    try:
        home = odoru_home()
        probe = home / ".doctor_write_test"
        probe.write_text("ok")
        probe.unlink()
    except OSError as e:
        return [_check("cache", FAIL, f"ODORU_HOME is not writable: {e}", "set ODORU_HOME to a writable folder")]
    sizes = {p.name: _du(p) for p in sorted(home.iterdir()) if p.is_dir()}
    free = shutil.disk_usage(home).free
    parts = ", ".join(f"{k} {v / 1e6:.0f} MB" for k, v in sizes.items()) or "empty"
    analysis = home / "analysis"  # api.analyze_song caches under ODORU_HOME
    n_an = len(list(analysis.glob("*.json"))) if analysis.is_dir() else 0
    st = OK if free > 2e9 else WARN
    return [_check("cache", st, f"{home} ({parts}); {n_an} cached song analyses; {free / 1e9:.0f} GB free",
                   "" if st == OK else "free some disk space (renders write PNG frames before encoding)")]


# ----------------------------------------------------------------------------- client configs
def launch_command() -> tuple[str, list[str], str]:
    """(command, args, how) to start this odoru installation as an MCP server, with absolute paths."""
    bindir = Path(sys.executable).parent
    script = next((p for p in (bindir / "odoru-mcp", bindir / "odoru-mcp.exe") if p.exists()), None)
    direct = _direct_url()
    ephemeral = "archive-v0" in sys.prefix or "builds-v0" in sys.prefix  # uvx's throwaway environments
    if script and not ephemeral:
        return str(script), [], "this installation's entry point"
    uvx = shutil.which("uvx") or shutil.which("uvx.exe")
    spec = direct or GIT_SPEC
    if uvx:
        return str(Path(uvx).resolve()), ["--from", spec, "odoru-mcp"], "uvx (absolute path)"
    return "uvx", ["--from", spec, "odoru-mcp"], "uvx (NOT found on PATH: install uv, https://docs.astral.sh/uv/)"


def _direct_url() -> str | None:
    """The source this copy was installed from (PEP 610 direct_url.json), as a `uvx --from` spec."""
    try:
        raw = importlib.metadata.distribution("odoru-mcp").read_text("direct_url.json")
    except importlib.metadata.PackageNotFoundError:
        return None
    if not raw:
        return None
    d = json.loads(raw)
    url = d.get("url", "")
    if "vcs_info" in d:
        rev = d["vcs_info"].get("requested_revision")
        return f"git+{url}" + (f"@{rev}" if rev else "")
    if url.startswith("file://") and not d.get("dir_info", {}).get("editable"):
        from urllib.parse import unquote, urlparse

        return unquote(urlparse(url).path)
    return None


def server_env() -> dict:
    """Env for GUI clients: the Blender odoru found, and a PATH that contains ffmpeg."""
    from . import blender

    env = {}
    loc = blender.locate_blender()
    if loc["exe"]:
        env["ODORU_BLENDER"] = loc["exe"]
    if os_key() != "windows":
        dirs = []
        for prog in ("ffmpeg", "ffprobe", "uvx"):
            exe = shutil.which(prog)
            if exe and str(Path(exe).parent) not in dirs:
                dirs.append(str(Path(exe).parent))
        for d in ("/usr/local/bin", "/opt/homebrew/bin", "/usr/bin", "/bin"):
            if d not in dirs and Path(d).is_dir():
                dirs.append(d)
        env["PATH"] = os.pathsep.join(dirs)
    return env


def client_configs() -> dict:
    cmd, args, how = launch_command()
    env = server_env()
    entry = {"command": cmd, "args": args, "env": env}
    desktop_path = {"macos": "~/Library/Application Support/Claude/claude_desktop_config.json",
                    "windows": r"%APPDATA%\Claude\claude_desktop_config.json",
                    "linux": "~/.config/Claude/claude_desktop_config.json (unofficial Linux builds)"}[os_key()]
    claude = ["claude", "mcp", "add", "odoru", "--scope", "user"]
    for k, v in env.items():
        claude += ["-e", f"{k}={v}"]
    claude += ["--", cmd, *args]
    vscode = json.dumps({"name": "odoru", "command": cmd, "args": args, "env": env}, ensure_ascii=False)
    return {
        "launch": {"command": cmd, "args": args, "how": how},
        "claude_code": shlex.join(claude),
        "claude_desktop": {"file": desktop_path, "json": {"mcpServers": {"odoru": entry}}},
        "cursor": {"file": "~/.cursor/mcp.json (or .cursor/mcp.json in a project)", "json": {"mcpServers": {"odoru": entry}}},
        "vscode": shlex.join(["code", "--add-mcp", vscode]),
    }


# ----------------------------------------------------------------------------- render proof
def render_proof() -> dict:
    """2 s draft of the CC0 demo through the full pipeline, then ffprobe. Kept in ODORU_HOME/doctor."""
    from . import api
    from .blender import odoru_home
    from .demo_assets import make_mannequin, make_song

    d = odoru_home() / "doctor"
    t0 = time.time()
    try:
        model = make_mannequin(d / "mannequin" / "odoru_mannequin.pmx")
        song = make_song(d / "odoru_demo_song.wav", d / "odoru_demo_vocals.wav")
        r = api.run_pipeline(song, model, d / "proof", start=7.0, duration=2.0, quality="draft", scale_percent=20,
                             vocals_path=str(d / "odoru_demo_vocals.wav"))
        video = r["video"]["video"]
        probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name:format=duration", "-of",
                                "json", video], capture_output=True, text=True, check=True)
        pj = json.loads(probe.stdout)
        codecs = sorted(s["codec_name"] for s in pj["streams"])
        dur = float(pj["format"]["duration"])
        ok = "h264" in codecs and "aac" in codecs and abs(dur - 2.0) < 0.3
        return _check("render proof", OK if ok else FAIL, f"{video}: {', '.join(codecs)}, {dur:.2f} s, "
                      f"{time.time() - t0:.0f} s wall", "" if ok else "see `odoru setup` output")
    except Exception as e:  # noqa: BLE001
        from .errors import to_tool_error

        return _check("render proof", FAIL, f"{time.time() - t0:.0f} s: {to_tool_error(e, 'doctor')}")


def run(render: bool = False) -> dict:
    checks = check_ffmpeg() + check_blender() + check_cache() + check_optional()
    if render:
        checks.append(render_proof())
    return {"ok": not any(c["status"] == FAIL for c in checks), "checks": checks, "configs": client_configs()}


def format_report(rep: dict) -> str:
    lines = ["odoru doctor", ""]
    for c in rep["checks"]:
        lines.append(f"  [{c['status']:>4}] {c['check']}: {c['detail']}")
        if c["fix"] and c["status"] != OK:
            lines.append(f"         fix: {c['fix']}")
    cf = rep["configs"]
    lines += ["", f"MCP client configs (server started as: {cf['launch']['how']})", "",
              "Claude Code:", "  " + cf["claude_code"], "",
              f"Claude Desktop ({cf['claude_desktop']['file']}):",
              json.dumps(cf["claude_desktop"]["json"], indent=2, ensure_ascii=False), "",
              f"Cursor ({cf['cursor']['file']}):", json.dumps(cf["cursor"]["json"], indent=2, ensure_ascii=False), "",
              "VS Code:", "  " + cf["vscode"], ""]
    lines.append("All checks passed." if rep["ok"] else "Some checks FAILED: see the fix lines above.")
    return "\n".join(lines)


def main(render_proof: bool = False, as_json: bool = False) -> int:
    rep = run(render_proof)
    print(json.dumps(rep, indent=1, ensure_ascii=False) if as_json else format_report(rep))
    return 0 if rep["ok"] else 1


__all__ = ["run", "main", "client_configs", "launch_command", "format_report"]
