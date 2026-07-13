import subprocess
import sys
from io import StringIO
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    generate_rays,
    load_camera,
    load_occupancy_grid,
    march_composite_numpy,
)

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
N_SMALL = 128


def main():
    resolution, aabbs, binaries = load_occupancy_grid()
    c2w, fx, fy, cx, cy = load_camera(0)
    origins, directions = generate_rays(c2w, fx, fy, cx, cy)

    expected = march_composite_numpy(
        origins[:N_SMALL], directions[:N_SMALL], resolution, aabbs, binaries
    )

    result = subprocess.run(
        ["pixi", "run", "mojo", str(HERE / "test_occupancy.mojo")],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    mojo_output = np.loadtxt(StringIO(result.stdout))
    mojo_color = mojo_output[:, :3]

    max_abs_diff = np.max(np.abs(mojo_color - expected))
    print(f"max_abs_diff vs numpy baseline (N={N_SMALL}): {max_abs_diff:.3e}")
    assert max_abs_diff < 1e-3, "Mojo kernel output diverges from numpy baseline"
    print("Mojo occupancy-marching kernel: correctness check PASSED")

    evaluated_fraction = mojo_output[:, 3].mean() / 1024
    print(
        f"mean fraction of candidate samples actually evaluated: {evaluated_fraction:.3%}"
    )


if __name__ == "__main__":
    main()
