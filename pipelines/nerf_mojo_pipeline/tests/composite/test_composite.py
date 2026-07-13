import subprocess
import sys
from io import StringIO
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import composite_numpy, generate_samples

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
N_SMALL = 1000


def main():
    sigma, rgb = generate_samples()
    expected = composite_numpy(sigma[:N_SMALL], rgb[:N_SMALL])

    result = subprocess.run(
        ["pixi", "run", "mojo", str(HERE / "test_composite.mojo")],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    mojo_output = np.loadtxt(StringIO(result.stdout))

    max_abs_diff = np.max(np.abs(mojo_output - expected))
    print(f"max_abs_diff vs numpy baseline (N={N_SMALL}): {max_abs_diff:.3e}")
    assert max_abs_diff < 1e-4, "Mojo kernel output diverges from numpy baseline"
    print("Mojo compositing kernel: correctness check PASSED")


if __name__ == "__main__":
    main()
