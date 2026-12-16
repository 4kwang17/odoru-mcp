"""Headless Blender backend: locate Blender, install MMD Tools into a project-owned
user dir (never touching the user's own Blender config), probe EEVEE, run jobs."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Callable

log = logging.getLogger("odoru")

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


# Blender 4.2 is MMD Tools 4.5.14's blender_version_min (its blender_manifest.toml); 4.5 LTS and 5.3 are tested.
MIN_BLENDER = (4, 2)
# Portable Blender for Linux x64 (`odoru setup --download-blender`). Pinned: version, size and sha256 below were read
# from download.blender.org/release/Blender4.5/ (blender-4.5.18.sha256) on 2026-12-17 and are cross-checked against
# the published .sha256 file at download time.
PORTABLE_VERSION = "4.5.18"
PORTABLE_FILE = f"blender-{PORTABLE_VERSION}-linux-x64.tar.xz"
PORTABLE_SIZE = 377_791_068
PORTABLE_SHA256 = "1109ac2261edee8d1074283ddefc6f150a7590e1d6c73ac00144ce64cc81ffad"
PORTABLE_BASE = "https://download.blender.org/release/Blender4.5/"
PORTABLE_URL = PORTABLE_BASE + PORTABLE_FILE
PORTABLE_SHA_URL = PORTABLE_BASE + f"blender-{PORTABLE_VERSION}.sha256"
MANUAL_URL = "https://www.blender.org/download/lts/4-5/"
UA = {"User-Agent": "odoru-mcp/0.1 (Blender fetch)"}


class BlenderNotFound(RuntimeError):
    pass


class BlenderTooOld(RuntimeError):
    pass


class BlenderBroken(BlenderNotFound):
    """A Blender executable that fails to run `--version` (no version printed and an error/exit status)."""


def standard_locations() -> list[str]:
    cands = ["/snap/bin/blender", "/usr/bin/blender", "/usr/local/bin/blender",
             "/Applications/Blender.app/Contents/MacOS/Blender",
             str(Path.home() / "Applications/Blender.app/Contents/MacOS/Blender")]
    if platform.system() == "Windows":
        base = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Blender Foundation"
        if base.exists():
            cands += [str(p / "blender.exe") for p in sorted(base.glob("Blender*"), reverse=True)]
    return cands


def portable_dir() -> Path:
    return odoru_home() / "blender" / PORTABLE_FILE.removesuffix(".tar.xz")


def portable_blender() -> str | None:
    exe = portable_dir() / "blender"
    return str(exe) if exe.is_file() else None


def _exe_in(p: Path) -> Path:
    """ODORU_BLENDER may name the executable, an extracted Blender folder or a macOS .app bundle."""
    if p.is_dir():
        for c in ("blender", "blender.exe", "Contents/MacOS/Blender"):
            if (p / c).is_file():
                return p / c
    return p


_VERSIONS: dict[tuple[str, int], tuple[tuple[int, ...] | None, str, str | None]] = {}


def blender_version_info(exe: str) -> tuple[tuple[int, ...] | None, str, str | None]:
    """(version tuple or None if it cannot be parsed, first output line, failure reason or None). The reason is set
    only when no version was printed AND the command failed (exception, timeout or non-zero exit): such a Blender
    cannot render either. Cached per executable and mtime."""
    try:
        key = (str(Path(exe).resolve()) + "|" + exe, os.stat(exe).st_mtime_ns)
    except OSError:
        key = (exe, 0)
    if key not in _VERSIONS:
        failed = None
        try:
            r = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=120,
                               encoding="utf-8", errors="replace")
            out = (r.stdout or "") + (r.stderr or "")
            if r.returncode != 0:
                failed = f"exited with status {r.returncode}"
        except (OSError, subprocess.SubprocessError) as e:
            out, failed = "", f"could not be started ({type(e).__name__}: {e})"
        m = re.search(r"Blender (\d+)\.(\d+)(?:\.(\d+))?", out)
        ver = tuple(int(x) for x in m.groups() if x is not None) if m else None
        first = next((ln.strip() for ln in out.splitlines() if ln.strip()), "")[:200]
        _VERSIONS[key] = (ver, first, failed if ver is None else None)
    return _VERSIONS[key]


def _vstr(v: tuple[int, ...] | None) -> str:
    return ".".join(map(str, v)) if v else "unknown"


def locate_blender() -> dict:
    """Search order: ODORU_BLENDER (used as given) -> PATH (>= 4.2) -> standard locations (>= 4.2) -> the portable
    Blender in ODORU_HOME. Returns {exe, version, source, warning, rejected[], env_missing}; exe is None if nothing
    usable was found. A Blender whose version cannot be parsed is accepted with a warning."""
    info: dict = {"exe": None, "version": None, "source": None, "warning": None, "rejected": [], "broken": [],
                  "env_missing": None}
    env = os.environ.get("ODORU_BLENDER")
    if env:
        p = _exe_in(Path(env).expanduser())
        if p.is_file():
            v, first, failed = blender_version_info(str(p))
            if failed:  # explicit choice: report it rather than silently falling back to another Blender
                info["broken"].append({"exe": str(p), "source": "ODORU_BLENDER", "reason": failed, "output": first})
                return _finish(info)
            info.update(exe=str(p), version=_vstr(v), source="ODORU_BLENDER", _v=v, _first=first)
            return _finish(info)
        info["env_missing"] = env
    seen = set()
    cands = [("PATH", shutil.which("blender"))] + [("standard location", c) for c in standard_locations()]
    cands.append(("portable (ODORU_HOME)", portable_blender()))
    for source, c in cands:
        if not c or not Path(c).is_file():
            continue
        real = str(Path(c).resolve())
        if real in seen:  # /snap/bin/blender is both on PATH and a standard location
            continue
        seen.add(real)
        v, first, failed = blender_version_info(c)
        if failed:
            info["broken"].append({"exe": c, "source": source, "reason": failed, "output": first})
            continue
        if v is not None and v[:2] < MIN_BLENDER:
            info["rejected"].append({"exe": c, "version": _vstr(v), "source": source})
            continue
        info.update(exe=c, version=_vstr(v), source=source, _v=v, _first=first)
        return _finish(info)
    return _finish(info)


def _finish(info: dict) -> dict:
    v, first = info.pop("_v", None), info.pop("_first", "")
    if info["exe"] and v is None:
        info["warning"] = (f"could not parse a version from `{info['exe']} --version` (got: {first!r}); continuing, "
                           f"but odoru needs Blender >= {_vstr(MIN_BLENDER)}")
    return info


def too_old_message(exe: str, version: str, source: str = "") -> str:
    from ..errors import blender_hint

    where = f" ({source})" if source else ""
    env = (" ODORU_BLENDER points to it: unset it or point it to a newer Blender (it overrides every other "
           "location, including odoru's portable copy).") if source == "ODORU_BLENDER" else ""
    return (f"Blender {version} at {exe}{where} is too old: odoru needs Blender >= {_vstr(MIN_BLENDER)}.{env}\n"
            f"Fix: {blender_hint()}")


def broken_message(b: dict) -> str:
    from ..errors import blender_hint

    out = f" Its output: {b['output']!r}." if b.get("output") else ""
    return (f"Blender at {b['exe']} ({b['source']}) does not run: `blender --version` {b['reason']}.{out}\n"
            "Fix: if it runs in your terminal, the MCP client starts odoru with a reduced environment (PATH): use "
            "the config printed by `odoru doctor`. Otherwise reinstall it, or " + blender_hint())


def require_blender() -> dict:
    """locate_blender() or raise BlenderNotFound / BlenderTooOld / BlenderBroken with the cause and the fix."""
    from ..errors import blender_hint

    info = locate_blender()
    if info["exe"] is None:
        if info["rejected"]:
            r = info["rejected"][0]
            raise BlenderTooOld(too_old_message(r["exe"], r["version"], r["source"]))
        if info["broken"]:
            raise BlenderBroken(broken_message(info["broken"][0]))
        extra = f" ODORU_BLENDER={info['env_missing']} does not exist." if info["env_missing"] else ""
        raise BlenderNotFound(f"Blender not found (odoru needs Blender >= {_vstr(MIN_BLENDER)}).{extra}\n"
                              f"Fix: {blender_hint()}")
    if info["version"] != "unknown" and tuple(int(x) for x in info["version"].split("."))[:2] < MIN_BLENDER:
        raise BlenderTooOld(too_old_message(info["exe"], info["version"], info["source"]))
    if info["warning"]:
        log.warning(info["warning"])
    return info


def find_blender() -> str | None:
    """Path of the Blender odoru will use (>= 4.2, or an explicit ODORU_BLENDER), or None."""
    return locate_blender()["exe"]


def _env() -> dict:
    env = dict(os.environ)
    env["BLENDER_USER_RESOURCES"] = str(user_resources())
    return env


def _wrap(cmd: list[str]) -> list[str]:
    w = os.environ.get("ODORU_BLENDER_WRAPPER")  # e.g. "flock /tmp/gpu.lock" on shared GPU boxes
    return shlex.split(w) + cmd if w else cmd


def blender_version(exe: str) -> str:
    return _vstr(blender_version_info(exe)[0])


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
    exe = require_blender()["exe"]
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


def probe(engine: str = "eevee", exe: str | None = None) -> dict:
    """Check Blender (version gate) + MMD Tools + headless engine by rendering a tiny frame."""
    if exe is None:
        try:
            loc = require_blender()
        except (BlenderNotFound, BlenderTooOld) as e:
            return {"ok": False, "error": str(e)}
        exe = loc["exe"]
        info = {"blender": exe, "version": loc["version"], "source": loc["source"]}
        if loc["warning"]:
            info["warning"] = loc["warning"]
    else:
        info = {"blender": exe, "version": blender_version(exe), "source": "explicit"}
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


# ----------------------------------------------------------------------------- portable Blender (Linux x64 only)
def _published_sha256() -> str | None:
    req = urllib.request.Request(PORTABLE_SHA_URL, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        for line in r.read().decode("utf-8", "replace").splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1].lstrip("*") == PORTABLE_FILE:
                return parts[0].lower()
    return None


def download_blender(progress: Callable[[str, float, str], None] | None = None, keep_archive: bool = False) -> dict:
    """Fetch the pinned official Blender LTS tarball into ODORU_HOME/blender (Linux x64 only).
    sha256 is checked against the value pinned in this file, and the pinned value is cross-checked against the
    published .sha256 file first. On other systems nothing is downloaded: the result says where to get Blender."""
    prog = progress or (lambda *_: None)
    system, machine = platform.system(), platform.machine().lower()
    if system != "Linux" or machine not in ("x86_64", "amd64"):
        from ..errors import blender_hint

        os_name = {"Darwin": "macos", "Windows": "windows"}.get(system, "linux")
        return {"ok": False, "downloaded": False, "platform": f"{system} {machine}", "download_page": MANUAL_URL,
                "message": "nothing downloaded: automatic download is only implemented for Linux x64. To install: "
                           + (blender_hint(os_name) if os_name != "linux" else
                              f"get Blender 4.5 LTS for your platform from {MANUAL_URL} and set ODORU_BLENDER.")}
    exe = portable_blender()
    if exe:
        return {"ok": True, "downloaded": False, "blender": exe, "version": PORTABLE_VERSION,
                "message": f"portable Blender {PORTABLE_VERSION} already installed"}
    root = odoru_home() / "blender"
    root.mkdir(parents=True, exist_ok=True)
    need = PORTABLE_SIZE * 5  # tarball + extracted tree (~1.3 GB) with margin
    free = shutil.disk_usage(root).free
    if free < need:
        raise RuntimeError(f"not enough disk space in {root}: {free / 1e9:.1f} GB free, about {need / 1e9:.1f} GB "
                           "needed for the Blender download; free some space or set ODORU_HOME to a bigger disk")
    t0 = time.time()
    prog("download", 0.0, f"checking {PORTABLE_SHA_URL}")
    published = None
    try:
        published = _published_sha256()
    except OSError as e:
        log.warning("could not fetch %s (%s); verifying against the pinned sha256 only", PORTABLE_SHA_URL, e)
    if published is not None and published != PORTABLE_SHA256:
        raise RuntimeError(f"the published sha256 for {PORTABLE_FILE} ({published}) differs from the one pinned in "
                           f"odoru ({PORTABLE_SHA256}); refusing to install. Update odoru or install Blender manually "
                           f"from {MANUAL_URL}")
    dl = odoru_home() / "downloads"
    dl.mkdir(parents=True, exist_ok=True)
    tar = dl / PORTABLE_FILE
    part = tar.with_name(tar.name + ".part")
    h = hashlib.sha256()
    got = 0
    req = urllib.request.Request(PORTABLE_URL, headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as f:
            last = -1.0
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                h.update(chunk)
                got += len(chunk)
                frac = got / PORTABLE_SIZE
                if frac - last >= 0.01:
                    last = frac
                    prog("download", 0.75 * frac, f"{got / 1e6:.0f} / {PORTABLE_SIZE / 1e6:.0f} MB")
    except BaseException:
        part.unlink(missing_ok=True)  # no half-downloaded 378 MB file left behind
        raise
    digest = h.hexdigest()
    if got != PORTABLE_SIZE or digest != PORTABLE_SHA256:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"Blender download check failed: {got} bytes, sha256 {digest} (expected {PORTABLE_SIZE} "
                           f"bytes, {PORTABLE_SHA256}); nothing was installed, try again")
    part.rename(tar)
    t_dl = time.time() - t0
    prog("extract", 0.78, f"extracting {PORTABLE_FILE}")
    tmp = Path(tempfile.mkdtemp(prefix=".extract_", dir=root))
    try:
        with tarfile.open(tar, "r:xz") as tf:
            tf.extractall(tmp, filter="data")
        src = tmp / portable_dir().name
        if not (src / "blender").is_file():
            raise RuntimeError(f"unexpected tarball layout: {src / 'blender'} missing")
        if portable_dir().exists():
            shutil.rmtree(portable_dir())
        src.rename(portable_dir())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if not keep_archive:
        tar.unlink(missing_ok=True)
    exe = portable_blender()
    prog("extract", 0.95, f"installed {exe}")
    return {"ok": True, "downloaded": True, "blender": exe, "version": PORTABLE_VERSION, "bytes": got,
            "sha256": digest, "published_sha256_checked": published is not None,
            "download_s": round(t_dl, 1), "total_s": round(time.time() - t0, 1),
            "archive": str(tar) if keep_archive else "deleted after extraction"}


def setup(engine: str = "eevee", download: bool = False,
          progress: Callable[[str, float, str], None] | None = None) -> dict:
    """`odoru setup [--download-blender]` and setup_backend: optional portable download, then the probe with the
    Blender that renders will actually use."""
    res: dict = {}
    if download:
        res["download"] = download_blender(progress)
        if not res["download"]["ok"]:
            res["ok"] = False
            res["error"] = res["download"]["message"]
            return res
    if progress and download:
        progress("probe", 0.96, f"probing {engine}")
    res.update(probe(engine))
    if download and res.get("blender") and res["blender"] != res["download"].get("blender"):
        res["note"] = (f"renders use {res['blender']} ({res.get('source')}); the portable Blender is used only when no "
                       f"Blender >= 4.2 is found first, or set ODORU_BLENDER={res['download'].get('blender')}")
    return res
