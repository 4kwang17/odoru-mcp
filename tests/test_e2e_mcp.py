"""End-to-end smoke test: start the MCP server over stdio with the official SDK client, list the tools,
get the CC0 demo assets from make_demo_assets, run the one-shot pipeline on them (4 s, 20 % resolution, draft)
and ffprobe the MP4. Skipped when Blender is not installed."""

import json
import os
import shutil
import subprocess
import sys
import time

import anyio
import pytest

from odoru.blender import find_blender

pytestmark = pytest.mark.skipif(find_blender() is None or shutil.which("ffprobe") is None,
                                reason="needs Blender and ffprobe")


def _payload(result):
    if getattr(result, "structured_content", None):
        sc = result.structured_content
        return sc.get("result", sc) if isinstance(sc, dict) else sc
    return json.loads(result.content[0].text)


def test_mcp_stdio_pipeline(tmp_path):
    from mcp.client.client import Client
    from mcp.client.stdio import StdioServerParameters

    out = tmp_path / "out"

    async def run():
        params = StdioServerParameters(command=sys.executable, args=["-m", "odoru.server"], env=dict(os.environ))
        async with Client(params, read_timeout_seconds=600) as client:
            tools = {t.name for t in (await client.list_tools()).tools}
            assert {"run_pipeline", "job_status", "generate_dance", "make_lipsync_vmd", "make_camera_vmd",
                    "render_video", "inspect_model", "check_model_terms", "make_demo_assets", "review_take"} <= tools
            t0 = time.perf_counter()
            assets = _payload(await client.call_tool("make_demo_assets", {"out_dir": str(tmp_path / "demo")}))
            assert time.perf_counter() - t0 < 5.0
            r = _payload(await client.call_tool("run_pipeline", {
                "song_path": assets["song_path"], "model_path": assets["model_path"], "out_dir": str(out),
                "start": 7.0, "duration": 4.0, "scale_percent": 20, "quality": "draft"}))
            job = r["job_id"]
            deadline = time.time() + 1500
            while time.time() < deadline:
                st = _payload(await client.call_tool("job_status", {"job_id": job}))
                if st["state"] in ("done", "failed"):
                    return st
                await anyio.sleep(3)
            raise AssertionError("pipeline timed out")

    st = anyio.run(run)
    assert st["state"] == "done", st
    video = st["result"]["video"]["video"]
    for name in ("dance.vmd", "lipsync.vmd", "camera.vmd"):
        assert (out / name).stat().st_size > 100
    probe = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", video],
                                      capture_output=True, text=True, check=True).stdout)
    kinds = {s["codec_type"] for s in probe["streams"]}
    assert kinds == {"video", "audio"}
    assert abs(float(probe["format"]["duration"]) - 4.0) < 0.3
