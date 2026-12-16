"""Regenerate the README demo exactly as an MCP client would: CC0 assets -> run_pipeline over stdio
-> docs/demo.mp4 + docs/demo.gif + docs/demo/*.vmd.

    uv run python scripts/make_demo.py /tmp/odoru-demo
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


async def main(work: Path):
    model = make_mannequin(work / "mannequin" / "odoru_mannequin.pmx")
    song = make_song(work / "odoru_demo_song.wav", work / "odoru_demo_vocals.wav")
    args = {
        "song_path": str(song), "model_path": str(model), "out_dir": str(work / "out"),
        "vocals_path": str(work / "odoru_demo_vocals.wav"), "start": 3.0, "duration": 12.5,
        "style": "cute", "resolution": "shorts",
    }
    print("run_pipeline", json.dumps(args, indent=1))
    params = StdioServerParameters(command=sys.executable, args=["-m", "odoru.server"], env=dict(os.environ))
    async with Client(params, read_timeout_seconds=600) as c:
        job = payload(await c.call_tool("run_pipeline", args))["job_id"]
        while True:
            st = payload(await c.call_tool("job_status", {"job_id": job, "log_lines": 1}))
            print(f"{st['state']} {st['progress']:.2f} {st['message']}", flush=True)
            if st["state"] in ("done", "failed"):
                break
            await anyio.sleep(10)
    if st["state"] != "done":
        raise SystemExit(json.dumps(st, indent=1))
    (work / "result.json").write_text(json.dumps(st["result"], indent=1, ensure_ascii=False))
    return st["result"]


if __name__ == "__main__":
    work = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/odoru-demo")
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = anyio.run(main, work)
    video = res["video"]["video"]
    docs = ROOT / "docs"
    (docs / "demo").mkdir(parents=True, exist_ok=True)
    for n in ("dance.vmd", "lipsync.vmd", "camera.vmd"):
        shutil.copy(work / "out" / n, docs / "demo" / n)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", video, "-vf", "scale=540:-2", "-c:v", "libx264", "-crf", "27",
                    "-preset", "slow", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart",
                    "-threads", "4", str(docs / "demo.mp4")], check=True)
    pal = work / "palette.png"
    vf = "fps=12,scale=300:-2:flags=lanczos"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", video, "-vf", f"{vf},palettegen=max_colors=96:stats_mode=diff",
                    str(pal)], check=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", video, "-i", str(pal), "-lavfi",
                    f"{vf}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle", str(docs / "demo.gif")],
                   check=True)
    print("done in", round(time.time() - t0), "s:", docs / "demo.mp4", docs / "demo.gif")
