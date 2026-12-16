"""Headless Blender backend: locate Blender, install MMD Tools into a project-owned
user dir (never touching the user's own Blender config), probe EEVEE, run jobs."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path
from typing import Callable

# MMD Tools (GPL-3.0-or-later) from the Blender Extensions platform; fetched at runtime, never vendored.
MMD_TOOLS_VERSION = "4.5.14"
MMD_TOOLS_SHA256 = "ed3b78184ae9862be0df04e2e147803d011ad067edd8c31029c92fb719e19a6f"
MMD_TOOLS_URL = (
    "https://extensions.blender.org/download/sha256:" + MMD_TOOLS_SHA256 + f"/add-on-mmd-tools-v{MMD_TOOLS_VERSION}.zip"
)
JOB_SCRIPT = Path(__file__).with_name("job.py")


def odoru_home() -> Path:
    p = Path(os.environ.get("ODORU_HOME", Path.home() / ".cache" / "odoru"))
    p.mkdir(parents=True, exist_ok=True)
    return p


def user_resources() -> Path:
    return odoru_home() / "blender-user"


def find_blender() -> str | None:
    env = os.environ.get("ODORU_BLENDER")
    if env and Path(env).exists():
        return env
    exe = shutil.which("blender")
    if exe:
        return exe
    cands = ["/snap/bin/blender", "/usr/bin/blender", "/Applications/Blender.app/Contents/MacOS/Blender"]
    if platform.system() == "Windows":
        base = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Blender Foundation"
        if base.exists():
            cands += [str(p / "blender.exe") for p in sorted(base.glob("Blender*"), reverse=True)]
    for c in cands:
        if Path(c).exists():
            return c
    return None


def _env() -> dict:
    env = dict(os.environ)
    env["BLENDER_USER_RESOURCES"] = str(user_resources())
    return env


def _wrap(cmd: list[str]) -> list[str]:
    w = os.environ.get("ODORU_BLENDER_WRAPPER")  # e.g. "flock /tmp/gpu.lock" on shared GPU boxes
    return shlex.split(w) + cmd if w else cmd


def blender_version(exe: str) -> str:
    out = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=120).stdout
    m = re.search(r"Blender (\d+\.\d+(?:\.\d+)?)", out)
    return m.group(1) if m else "unknown"


def mmd_tools_installed() -> bool:
    return (user_resources() / "extensions" / "user_default" / "mmd_tools" / "__init__.py").exists()


def install_mmd_tools(exe: str, zip_path: str | None = None) -> str:
    """Download (sha256-checked) and install MMD Tools into odoru's own Blender user dir."""
    if mmd_tools_installed():
        return "already installed"
    zip_path = zip_path or os.environ.get("ODORU_MMD_TOOLS_ZIP")
    if not zip_path:
        dl = odoru_home() / "downloads"
        dl.mkdir(parents=True, exist_ok=True)
        zp = dl / f"add-on-mmd-tools-v{MMD_TOOLS_VERSION}.zip"
        if not zp.exists():
            req = urllib.request.Request(MMD_TOOLS_URL, headers={"User-Agent": "odoru-mcp/0.1 (MMD Tools fetch)"})
            with urllib.request.urlopen(req, timeout=120) as r, open(zp.with_suffix(".part"), "wb") as f:
                shutil.copyfileobj(r, f)
            zp.with_suffix(".part").rename(zp)
        digest = hashlib.sha256(zp.read_bytes()).hexdigest()
        if digest != MMD_TOOLS_SHA256:
            zp.unlink(missing_ok=True)
            raise RuntimeError(f"MMD Tools download hash mismatch ({digest})")
        zip_path = str(zp)
    user_resources().mkdir(parents=True, exist_ok=True)
    cmd = [exe, "-b", "--offline-mode", "--command", "extension", "install-file", "-r", "user_default", "-e", zip_path]
    r = subprocess.run(cmd, capture_output=True, text=True, env=_env(), timeout=600)
    if not mmd_tools_installed():
        raise RuntimeError("MMD Tools install failed:\n" + (r.stdout + r.stderr)[-2000:])
    return f"installed MMD Tools {MMD_TOOLS_VERSION} into {user_resources()}"


def run_job(config: dict, on_progress: Callable[[int, int], None] | None = None,
            on_log: Callable[[str], None] | None = None, timeout: float | None = None) -> dict:
    exe = find_blender()
    if not exe:
        raise RuntimeError("Blender not found. Install Blender 4.2+ (5.x tested) or set ODORU_BLENDER=/path/to/blender")
    install_mmd_tools(exe)
    frames_dir = Path(config["frames_dir"])
    frames_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = frames_dir / "job_config.json"
    cfg_path.write_text(json.dumps(config, ensure_ascii=False, indent=1), encoding="utf-8")
    cmd = _wrap([exe, "-b", "--offline-mode", "--python-exit-code", "1", "--python", str(JOB_SCRIPT), "--", str(cfg_path)])
    tail: list[str] = []
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=_env(),
                            encoding="utf-8", errors="replace")
    failed = False
    try:
        for line in proc.stdout:  # type: ignore[union-attr]
            line = line.rstrip()
            if line.startswith("ODORU_PROGRESS") and on_progress:
                a, b = line.split()[1].split("/")
                on_progress(int(a), int(b))
                continue
            if line.startswith("Fra:") or not line.strip():
                continue
            if line.startswith("ODORU_FAILED"):
                failed = True
            tail.append(line)
            tail[:] = tail[-200:]
            if on_log:
                on_log(line)
        proc.wait(timeout=timeout)
    finally:
        if proc.poll() is None:
            proc.kill()
    report_path = frames_dir / "blender_report.json"
    if failed or proc.returncode != 0 or not report_path.exists():
        raise RuntimeError("Blender job failed:\n" + "\n".join(tail[-40:]))
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    rep["blender"] = exe
    return rep


def probe(engine: str = "eevee") -> dict:
    """Check Blender + MMD Tools + headless engine by rendering a tiny frame."""
    exe = find_blender()
    if not exe:
        return {"ok": False, "error": "Blender not found (set ODORU_BLENDER)"}
    info = {"blender": exe, "version": blender_version(exe)}
    try:
        info["mmd_tools"] = install_mmd_tools(exe)
    except Exception as e:  # noqa: BLE001
        info.update(ok=False, error=str(e))
        return info
    with tempfile.TemporaryDirectory(prefix="odoru_probe_") as td:
        script = Path(td) / "probe.py"
        out = Path(td) / "probe.png"
        script.write_text(
            "import bpy, addon_utils\n"
            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            "addon_utils.enable('bl_ext.user_default.mmd_tools', default_set=True)\n"
            "assert hasattr(bpy.ops.mmd_tools, 'import_model')\n"
            "s=bpy.context.scene\n"
            "items=[i.identifier for i in bpy.types.RenderSettings.bl_rna.properties['engine'].enum_items]\n"
            f"want={engine!r}\n"
            "eng={'eevee':'BLENDER_EEVEE' if 'BLENDER_EEVEE' in items else 'BLENDER_EEVEE_NEXT','workbench':'BLENDER_WORKBENCH','cycles':'CYCLES'}[want]\n"
            "s.render.engine=eng\n"
            "bpy.ops.mesh.primitive_cube_add()\n"
            "c=bpy.data.objects.new('c', bpy.data.cameras.new('c')); s.collection.objects.link(c); s.camera=c\n"
            "c.location=(0,-6,0); c.rotation_euler=(1.5708,0,0)\n"
            "s.render.resolution_x=s.render.resolution_y=64\n"
            f"s.render.filepath={str(out)!r}\n"
            "bpy.ops.render.render(write_still=True)\n"
            "print('ODORU_PROBE_OK', eng)\n"
        )
        try:
            r = subprocess.run(_wrap([exe, "-b", "--offline-mode", "--python-exit-code", "1", "--python", str(script)]),
                               capture_output=True, text=True, env=_env(), timeout=600)
            ok = "ODORU_PROBE_OK" in r.stdout and out.exists()
            info["engine_ok"] = ok
            info["engine"] = engine
            if not ok:
                info["error"] = (r.stdout + r.stderr)[-1500:]
        except subprocess.TimeoutExpired:
            info["engine_ok"] = False
            info["error"] = "probe timed out"
    info["ok"] = bool(info.get("engine_ok"))
    return info
