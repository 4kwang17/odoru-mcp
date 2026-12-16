"""docs/social-preview.png (1280x640): a storyboard sheet in review_take's own visual language (paper, camera
gates, 5x7 pencil type) holding three frames of the README demo takes and the beat/shot lanes of its review.

    uv run python scripts/make_social_preview.py <make_demo work_dir>

Needs the work dir written by scripts/make_demo.py (out/video.mp4, fancam/video.mp4, the demo assets) and the
system font "Noto Serif CJK JP" (Black) through fontconfig for the 踊る title; no font is shipped in this repo.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np

from odoru.review import GATE, INK, OK, PAPER, PENCIL, _Canvas, review_take

ROOT = Path(__file__).resolve().parents[1]
W, H = 1280, 640
PW, PH, GAP, X0, Y0 = 228, 406, 16, 520, 40
PANELS = [("out", 6.5, "#1 LOW HERO", "FEET IN FRAME"), ("out", 4.8, "#2 CLOSE", "ON THE DROP"),
          ("fancam", 9.0, "#3 FANCAM", "ONE TAKE")]


def frame_rgb(video: Path, t: float) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", str(video), "-frames:v", "1", "-vf",
                          f"scale={PW}:{PH}:flags=lanczos", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(PH, PW, 3)


def png_rgb(path: Path) -> np.ndarray:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=width,height", "-of", "csv=p=0",
                          str(path)], check=True, capture_output=True, text=True).stdout.strip().split(",")
    w, h = int(out[0]), int(out[1])
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(h, w, 3)


def main(work: Path) -> Path:
    cv = _Canvas(W, H, PAPER)
    for i, (take, t, title, sub) in enumerate(PANELS):
        x = X0 + i * (PW + GAP)
        cv.rect(x - 3, Y0 - 3, x + PW + 3, Y0 + PH + 3, GATE)
        cv.a[Y0:Y0 + PH, x:x + PW] = frame_rgb(work / take / "video.mp4", t)
        cv.text(x, Y0 + PH + 14, title, INK, 2)
        cv.text(x, Y0 + PH + 34, sub, PENCIL, 2)
        cv.text(x, Y0 + PH + 54, "IN 100%", OK, 2)
    # the beat + shot lanes of review_take's storyboard for the MV take (real data, no rendering involved)
    sb = work / "social_review.png"
    review_take(work / "odoru_demo_song.wav", work / "mannequin" / "odoru_mannequin.pmx", work / "out" / "dance.vmd",
                work / "out" / "camera.vmd", sb, 9 / 16, start=3.0, duration=12.5)
    lanes = png_rgb(sb)[332:402, 0:960]
    cv.a[548:618, 300:1260] = lanes[:, :960]
    cv.text(48, 556, "REVIEW_TAKE", INK, 2)
    cv.text(48, 576, "NO RENDER", PENCIL, 2)
    cv.text(48, 596, "1 S", PENCIL, 2)
    cv.text(48, 262, "ODORU-MCP", INK, 6)
    for k, line in enumerate(["SONG + YOUR .PMX", "-> DANCE  LIPS  CAMERA", "   3 STANDARD VMDS", "-> MMD VIDEO",
                              "   HEADLESS BLENDER"]):
        cv.text(48, 336 + k * 30, line, INK if line[0] != " " else PENCIL, 3)
    base = work / "social_base.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-i", "-",
                    "-frames:v", "1", str(base)], input=cv.a.tobytes(), check=True)
    out = ROOT / "docs" / "social-preview.png"
    ink = "0x%02x%02x%02x" % INK
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(base), "-vf",
                    f"drawtext=font='Noto Serif CJK JP Black':text='踊る':fontsize=184:fontcolor={ink}:x=40:y=36",
                    "-frames:v", "1", str(out)], check=True)
    return out


if __name__ == "__main__":
    print(main(Path(sys.argv[1]).resolve()))
