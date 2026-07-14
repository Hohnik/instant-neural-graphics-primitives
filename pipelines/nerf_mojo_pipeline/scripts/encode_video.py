"""Assembles the per-frame flythrough PNGs (renders/flythrough_frames/,
written by save_flythrough_frames.py) into an mp4.

The Mojo kernel renders a ONE-WAY sweep of the turntable (leftmost ->
rightmost trained angle). To make a seamless loop we mirror that sweep -
play it forward, then backward - so the video ends where it started with
no cut. Only the forward frames have to be rendered; the return trip is
free. (The frames are already densely interpolated, ~2 deg apart, so the
motion is smooth on its own - no crossfading needed.)
"""

import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
FRAMES_DIR = REPO_ROOT / "renders" / "flythrough_frames"
OUT_PATH = REPO_ROOT / "renders" / "flythrough.mp4"

FPS = 30


def main():
    frame_paths = sorted(FRAMES_DIR.glob("frame_*.png"))
    if not frame_paths:
        sys.exit(f"no frames found in {FRAMES_DIR} - run the render first")
    n = len(frame_paths)

    # forward 0..n-1, then backward n-2..1 (excluding the endpoints so they
    # aren't held for two frames at the turnaround / loop point)
    order = list(range(n)) + list(range(n - 2, 0, -1))

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for out_index, src in enumerate(order):
            Image.open(frame_paths[src]).save(tmp_dir / f"{out_index:05d}.png")

        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-framerate",
                str(FPS),
                "-i",
                str(tmp_dir / "%05d.png"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-vf",
                "pad=ceil(iw/2)*2:ceil(ih/2)*2",  # x264 needs even dims
                str(OUT_PATH),
            ],
            check=True,
            capture_output=True,
        )
    print(
        f"wrote {OUT_PATH} ({len(order)} frames @ {FPS}fps, {n} rendered + mirrored return)"
    )


if __name__ == "__main__":
    main()
