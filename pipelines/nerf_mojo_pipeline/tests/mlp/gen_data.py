"""Writes the shared MLP weights + input rows to raw float32 (and float16)
binary files under data/mlp/ so the Mojo implementation, tests, and
benchmarks all load the exact same data as the numpy/PyTorch baselines.
weights.bin layout (flat, concatenated, in this order):
w1 (INPUT_DIM*HIDDEN_DIM), b1 (HIDDEN_DIM), w2 (HIDDEN_DIM*HIDDEN_DIM),
b2 (HIDDEN_DIM), w3 (HIDDEN_DIM*OUTPUT_DIM), b3 (OUTPUT_DIM).
input.bin is (N_ROWS, INPUT_DIM) row-major.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import generate_input, generate_weights

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "mlp"


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    w1, b1, w2, b2, w3, b3 = generate_weights()
    x = generate_input()

    flat = np.concatenate(
        [w1.flatten(), b1, w2.flatten(), b2, w3.flatten(), b3]
    ).astype(np.float32)
    flat.tofile(DATA_DIR / "weights.bin")
    x.tofile(DATA_DIR / "input.bin")
    print(f"wrote weights.bin: {flat.shape} {flat.dtype} ({flat.nbytes} bytes)")
    print(f"wrote input.bin: {x.shape} {x.dtype} ({x.nbytes} bytes)")

    flat.astype(np.float16).tofile(DATA_DIR / "weights_fp16.bin")
    x.astype(np.float16).tofile(DATA_DIR / "input_fp16.bin")
    print(
        f"wrote weights_fp16.bin: {flat.shape} float16 ({flat.astype(np.float16).nbytes} bytes)"
    )
    print(
        f"wrote input_fp16.bin: {x.shape} float16 ({x.astype(np.float16).nbytes} bytes)"
    )


if __name__ == "__main__":
    main()
