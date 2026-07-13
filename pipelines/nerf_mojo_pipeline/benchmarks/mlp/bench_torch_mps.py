import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "tests" / "mlp"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import (
    HIDDEN_DIM,
    INPUT_DIM,
    N_ROWS,
    OUTPUT_DIM,
    generate_input,
    generate_weights,
)
from record import record

WARMUP_RUNS = 2
TIMED_RUNS = 10


def mlp_forward_torch(x, weights_t):
    w1, b1, w2, b2, w3, b3 = weights_t
    h1 = torch.relu(x @ w1 + b1)
    h2 = torch.relu(h1 @ w2 + b2)
    return h2 @ w3 + b3


def main():
    device = torch.device("mps")

    weights_np = generate_weights()
    x_np = generate_input()

    weights_t = tuple(torch.from_numpy(w).to(device) for w in weights_np)
    x_t = torch.from_numpy(x_np).to(device)

    for _ in range(WARMUP_RUNS):
        mlp_forward_torch(x_t, weights_t)
        torch.mps.synchronize()

    times = []
    for _ in range(TIMED_RUNS):
        t0 = time.perf_counter()
        output = mlp_forward_torch(x_t, weights_t)
        torch.mps.synchronize()
        times.append(time.perf_counter() - t0)

    mean_time = sum(times) / len(times)
    print(f"PyTorch (MPS): mean {mean_time * 1000:.3f} ms over {TIMED_RUNS} runs")

    expected = np.load(Path(__file__).resolve().parent / "expected.npz")["output"]
    max_abs_diff = np.max(np.abs(output.cpu().numpy() - expected))
    print(f"max_abs_diff vs numpy baseline: {max_abs_diff:.3e}")
    assert max_abs_diff < 1e-4, "PyTorch MPS output diverges from numpy baseline"

    numpy_time = None
    results_csv = Path(__file__).resolve().parent.parent / "results.csv"
    with results_csv.open() as f:
        for row in csv.DictReader(f):
            if row["phase"] == "phase3_mlp" and row["implementation"] == "numpy_cpu":
                numpy_time = float(row["mean_time_s"])
    speedup = (numpy_time / mean_time) if numpy_time else 0.0

    record(
        phase="phase3_mlp",
        implementation="pytorch_mps",
        problem_size=f"N={N_ROWS} rows, {INPUT_DIM}->{HIDDEN_DIM}->{HIDDEN_DIM}->{OUTPUT_DIM}",
        mean_time_s=mean_time,
        num_runs=TIMED_RUNS,
        speedup_vs_cpu=speedup,
        notes="Apple M1 base, 8GB; correctness OK",
    )


if __name__ == "__main__":
    main()
