"""Writes ray origins/directions for every real camera frame (concatenated,
frame-major) to data/pipeline/ for the Mojo renderer (src/pipeline.mojo).
Reuses Phase 5's already-extracted occupancy grid/AABBs directly
(data/occupancy/aabbs.bin, occupancy.bin) rather than duplicating them -
all Mojo programs in this repo run with the repo root as cwd, so
cross-directory relative paths just work.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frames import FRAME_HEIGHT, FRAME_WIDTH, generate_rays_all_frames, num_real_frames

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "pipeline"


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    n_frames = num_real_frames()
    origins, directions = generate_rays_all_frames()
    origins.tofile(DATA_DIR / "ray_origins.bin")
    directions.tofile(DATA_DIR / "ray_directions.bin")
    print(
        f"wrote {n_frames} frames x {FRAME_WIDTH}x{FRAME_HEIGHT} rays "
        f"({origins.shape[0]} total) to data/pipeline/ray_origins.bin / ray_directions.bin"
    )


if __name__ == "__main__":
    main()
