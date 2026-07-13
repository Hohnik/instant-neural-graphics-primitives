import subprocess
import sys
from io import StringIO
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import generate_input, generate_weights, mlp_forward_numpy

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
N_SMALL = 1000


def main():
    weights = generate_weights()
    x = generate_input()[:N_SMALL]
    expected = mlp_forward_numpy(x, weights)

    result = subprocess.run(
        ["pixi", "run", "mojo", str(HERE / "test_mlp.mojo")],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    mojo_output = np.loadtxt(StringIO(result.stdout))

    max_abs_diff = np.max(np.abs(mojo_output - expected))
    print(f"max_abs_diff vs numpy baseline (N={N_SMALL}): {max_abs_diff:.3e}")
    assert max_abs_diff < 5e-2, "Mojo kernel output diverges from numpy baseline"
    print("Mojo fused fp16 MLP kernel: correctness check PASSED")


if __name__ == "__main__":
    main()
