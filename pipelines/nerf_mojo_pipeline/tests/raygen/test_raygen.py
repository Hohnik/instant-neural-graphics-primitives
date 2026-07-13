import subprocess
import sys
from io import StringIO
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import generate_rays_numpy

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent


def main():
    expected_origins, expected_dirs = generate_rays_numpy(width=8, height=8)

    result = subprocess.run(
        ["pixi", "run", "mojo", str(HERE / "test_raygen.mojo")],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    data = np.loadtxt(StringIO(result.stdout))
    mojo_origins = data[:, 0:3]
    mojo_dirs = data[:, 3:6]

    max_abs_diff = max(
        np.max(np.abs(mojo_origins - expected_origins)),
        np.max(np.abs(mojo_dirs - expected_dirs)),
    )
    print(f"max_abs_diff vs numpy baseline (8x8 grid): {max_abs_diff:.3e}")
    assert max_abs_diff < 1e-4, "Mojo kernel output diverges from numpy baseline"
    print("Mojo raygen kernel: correctness check PASSED")


if __name__ == "__main__":
    main()
