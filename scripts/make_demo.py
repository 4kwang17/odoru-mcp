"""Regenerate the README demo exactly as an MCP client would: CC0 assets -> run_pipeline over stdio, twice
(the MV take with camera_style='dynamic' at full size, then the same call with camera_style='fancam' at 40 %)
-> docs/demo.mp4 (MV take with sound) + docs/demo.gif (both takes side by side) + docs/demo/*.vmd.

    uv run python scripts/make_demo.py <work_dir> [--mv-only] [--compose-only]

--mv-only renders just the MV take (the original core benchmark) and writes the single-take GIF.
--compose-only skips the two tool calls and rebuilds docs/ from a work_dir this script already rendered into.

The side-by-side GIF labels each half in review_take's 5x7 pencil type (no font file) and starts its loop at the
MV take's first cut, the punch-in on the drop, so its first frame already shows the two cameras differ. The loop
is still seamless: the GIF ends on the frame before the one it starts with. demo.mp4 stays in song order.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import anyio
from mcp.client.client import Client
from mcp.client.stdio import StdioServerParameters

from odoru.demo_assets import make_mannequin, make_song

ROOT = Path(__file__).resolve().parents[1]


def payload(r):
    sc = getattr(r, "structured_content", None)
    if sc:
        return sc.get("result", sc) if isinstance(sc, dict) else sc
    return json.loads(r.content[0].text)


async def run_job(c, args: dict) -> dict:
    print("run_pipeline", json.dumps(args, indent=1), flush=True)
    job = payload(await c.call_tool("run_pipeline", args))["job_id"]
    while True:
        st = payload(await c.call_tool("job_status", {"job_id": job, "log_lines": 1}))
        print(f"{st['state']} {st['progress']:.2f} {st['message']}", flush=True)
        if st["state"] in ("done", "failed"):
            break
        await anyio.sleep(10)
    if st["state"] != "done":
        raise SystemExit(json.dumps(st, indent=1))
    return st["result"]


async def main(work: Path, fancam: bool):
    model = make_mannequin(work / "mannequin" / "odoru_mannequin.pmx")
    song = make_song(work / "odoru_demo_song.wav", work / "odoru_demo_vocals.wav")
    args = {
        "song_path": str(song), "model_path": str(model), "out_dir": str(work / "out"),
        "vocals_path": str(work / "odoru_demo_vocals.wav"), "start": 3.0, "duration": 12.5,
        "style": "cute", "resolution": "shorts",
    }
    params = StdioServerParameters(command=sys.executable, args=["-m", "odoru.server"], env=dict(os.environ))
    results = {}
    async with Client(params, read_timeout_seconds=600) as c:
        t0 = time.time()
        results["mv"] = await run_job(c, args)
        results["mv_wall_s"] = round(time.time() - t0, 1)
        if fancam:
            t0 = time.time()
            results["fancam"] = await run_job(c, args | {"out_dir": str(work / "fancam"), "camera_style": "fancam",
                                                         "scale_percent": 40})
            results["fancam_wall_s"] = round(time.time() - t0, 1)
    (work / "result.json").write_text(json.dumps(results, indent=1, ensure_ascii=False))
    return results


def ff(*a: str) -> None:
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-threads", "4", *a], check=True)


def tag(path: Path, text: str) -> Path:
    """A paper label with pencil type, in review_take's storyboard style."""
    from odoru.review import INK, PAPER, _Canvas

    cv = _Canvas(12 * len(text) + 10, 24, PAPER)
    cv.text(6, 5, text, INK, 2)
    cv.frame(0, 0, cv.w, cv.h, INK, 1)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{cv.w}x{cv.h}",
                    "-i", "-", "-frames:v", "1", str(path)], input=cv.a.tobytes(), check=True)
    return path


if __name__ == "__main__":
    pos = [a for a in sys.argv[1:] if not a.startswith("--")]
    fancam = "--mv-only" not in sys.argv
    work = Path(pos[0] if pos else "odoru-demo").resolve()
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if "--compose-only" in sys.argv:
        res = json.loads((work / "result.json").read_text(encoding="utf-8"))
        fancam = "fancam" in res
    else:
        res = anyio.run(main, work, fancam)
    video = res["mv"]["video"]["video"]
    docs = ROOT / "docs"
    (docs / "demo").mkdir(parents=True, exist_ok=True)
    for n in ("dance.vmd", "lipsync.vmd", "camera.vmd"):
        shutil.copy(work / "out" / n, docs / "demo" / n)
    ff("-i", video, "-vf", "scale=540:-2", "-c:v", "libx264", "-crf", "27", "-preset", "slow", "-pix_fmt", "yuv420p",
       "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", str(docs / "demo.mp4"))
    pal = work / "palette.png"
    if fancam:
        shutil.copy(work / "fancam" / "camera.vmd", docs / "demo" / "camera_fancam.vmd")
        both = work / "side_by_side.mp4"  # MV take | 8 px gap | fancam take, 240x426 each, labelled
        shots = res["mv"]["camera"]["shots"]
        k = round(shots[1]["start_s"] * 30) if len(shots) > 1 else 0  # 30 fps frame of the first MV cut
        ff("-i", video, "-i", res["fancam"]["video"]["video"],
           "-i", str(tag(work / "tag_mv.png", "DYNAMIC: MV CUTS")),
           "-i", str(tag(work / "tag_fancam.png", "FANCAM: ONE TAKE")), "-filter_complex",
           "[0:v]scale=240:426:flags=lanczos[a];[1:v]scale=240:426:flags=lanczos,pad=248:426:8:0:color=0x1d1b26[b];"
           "[a][b]hstack[h];[h][2:v]overlay=6:6[h2];[h2][3:v]overlay=254:6"
           + (f",split[s1][s2];[s1]trim=start_frame={k},setpts=PTS-STARTPTS[p];"
              f"[s2]trim=end_frame={k},setpts=PTS-STARTPTS[q];[p][q]concat=n=2:v=1:a=0" if k > 0 else ""),
           "-an", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(both))
        src, vf, colors, bayer = both, "fps=10", 48, 5  # 48 colours keep the 488 px GIF under 4 MB
    else:
        src, vf, colors, bayer = Path(video), "fps=10,scale=280:-2:flags=lanczos", 80, 4
    ff("-i", str(src), "-vf", f"{vf},palettegen=max_colors={colors}:stats_mode=diff", str(pal))
    ff("-i", str(src), "-i", str(pal), "-lavfi",
       f"{vf}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale={bayer}:diff_mode=rectangle", str(docs / "demo.gif"))
    print("done in", round(time.time() - t0), "s:", docs / "demo.mp4", docs / "demo.gif")
