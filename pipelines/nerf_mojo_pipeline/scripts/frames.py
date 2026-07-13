"""Real multi-frame pipeline integration (Phase 6).

Renders a short sequence using ALL of the real data Phase 5 validated
(real camera poses, real occupancy grid) at a larger, more frame-like
resolution, across every real camera in transforms.json rather than just
one. Reuses Phase 5's loaders directly instead of duplicating the
extracted checkpoint data - see tests/occupancy/common.py and
extract_checkpoint.py for what's real vs. placeholder here (short version:
poses and occupancy grid are real; per-sample sigma/rgb is still a
placeholder standing in for the network, since tinycudann's packed
hash-grid+MLP weights aren't safely extractable - see MOJO_NGP_PLAN.md
SS7 Phase 5/6).
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tests" / "occupancy"))
from common import generate_rays, load_camera  # noqa: E402

DATA_DIR = REPO_ROOT / "data" / "occupancy"

FRAME_WIDTH = 400
FRAME_HEIGHT = 300
MAX_SAMPLES = 1024


def num_real_frames():
    import json

    with (DATA_DIR / "transforms.json").open() as f:
        return len(json.load(f)["frames"])


def generate_rays_all_frames(width=FRAME_WIDTH, height=FRAME_HEIGHT):
    """Returns (origins, directions), each (n_frames*width*height, 3)
    float32, one real camera's rays per frame, concatenated frame-major."""
    import numpy as np

    n_frames = num_real_frames()
    all_origins = []
    all_directions = []
    for frame_index in range(n_frames):
        c2w, fx, fy, cx, cy = load_camera(frame_index, target_width=width)
        origins, directions = generate_rays(
            c2w, fx, fy, cx, cy, width=width, height=height
        )
        all_origins.append(origins)
        all_directions.append(directions)
    return np.concatenate(all_origins, axis=0), np.concatenate(all_directions, axis=0)
