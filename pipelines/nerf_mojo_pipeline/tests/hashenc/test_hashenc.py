import subprocess
import sys
from io import StringIO
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import generate_hash_tables, generate_points, hash_encode_numpy

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
N_SMALL = 1000


def main():
    hash_tables = generate_hash_tables()
    points = generate_points()[:N_SMALL]
    expected = hash_encode_numpy(points, hash_tables)

    result = subprocess.run(
        ["pixi", "run", "mojo", str(HERE / "test_hashenc.mojo")],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    mojo_output = np.loadtxt(StringIO(result.stdout))

    max_abs_diff = np.max(np.abs(mojo_output - expected))
    print(f"max_abs_diff vs numpy baseline (N={N_SMALL}): {max_abs_diff:.3e}")
    assert max_abs_diff < 1e-4, "Mojo kernel output diverges from numpy baseline"
    print("Mojo hash-encoding kernel: correctness check PASSED")


if __name__ == "__main__":
    main()
