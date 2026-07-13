"""Writes the real occupancy grid + real camera rays to raw binary files
under data/occupancy/ so the Mojo implementation and tests can load the
exact same data as the numpy/PyTorch baselines. Requires
scripts/extract_checkpoint.py to have been run first (occupancy_grid.npz,
transforms.json, dataparser_transforms.json already present there).
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import generate_rays, load_camera, load_occupancy_grid

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "occupancy"


def main():
    resolution, aabbs, binaries = load_occupancy_grid()
    c2w, fx, fy, cx, cy = load_camera(0)
    origins, directions = generate_rays(c2w, fx, fy, cx, cy)

    origins.tofile(DATA_DIR / "ray_origins.bin")
    directions.tofile(DATA_DIR / "ray_directions.bin")
    aabbs.astype(np.float32).tofile(DATA_DIR / "aabbs.bin")
    binaries.astype(np.float32).tofile(
        DATA_DIR / "occupancy.bin"
    )  # bool -> float32, simplest for Mojo to read

    print(f"wrote ray_origins.bin / ray_directions.bin: {origins.shape}")
    print(f"wrote aabbs.bin: {aabbs.shape}")
    print(f"wrote occupancy.bin: {binaries.shape} (as float32 0.0/1.0)")


if __name__ == "__main__":
    main()
