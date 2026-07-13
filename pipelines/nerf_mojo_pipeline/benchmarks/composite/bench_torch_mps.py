import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent.parent / "tests" / "composite")
)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import DELTA, N_RAYS, SAMPLES_PER_RAY, generate_samples
from record import record

WARMUP_RUNS = 2
TIMED_RUNS = 10


def composite_torch(sigma, rgb, delta=DELTA):
    alpha = 1.0 - torch.exp(-sigma * delta)
    one_minus_alpha = 1.0 - alpha
    T = torch.cumprod(one_minus_alpha, dim=1)
    ones = torch.ones((sigma.shape[0], 1), dtype=sigma.dtype, device=sigma.device)
    T = torch.cat([ones, T[:, :-1]], dim=1)
    weight = T * alpha
    return torch.sum(weight.unsqueeze(-1) * rgb, dim=1)


def main():
    device = torch.device("mps")

    sigma_np, rgb_np = generate_samples()
    sigma_t = torch.from_numpy(sigma_np).to(device)
    rgb_t = torch.from_numpy(rgb_np).to(device)

    for _ in range(WARMUP_RUNS):
        composite_torch(sigma_t, rgb_t)
        torch.mps.synchronize()

    times = []
    for _ in range(TIMED_RUNS):
        t0 = time.perf_counter()
        color = composite_torch(sigma_t, rgb_t)
        torch.mps.synchronize()
        times.append(time.perf_counter() - t0)

    mean_time = sum(times) / len(times)
    print(f"PyTorch (MPS): mean {mean_time * 1000:.3f} ms over {TIMED_RUNS} runs")

    expected = np.load(Path(__file__).resolve().parent / "expected.npz")["color"]
    max_abs_diff = np.max(np.abs(color.cpu().numpy() - expected))
    print(f"max_abs_diff vs numpy baseline: {max_abs_diff:.3e}")
    assert max_abs_diff < 1e-4, "PyTorch MPS output diverges from numpy baseline"

    numpy_time = None
    results_csv = Path(__file__).resolve().parent.parent / "results.csv"
    with results_csv.open() as f:
        for row in csv.DictReader(f):
            if (
                row["phase"] == "phase4_composite"
                and row["implementation"] == "numpy_cpu"
            ):
                numpy_time = float(row["mean_time_s"])
    speedup = (numpy_time / mean_time) if numpy_time else 0.0

    record(
        phase="phase4_composite",
        implementation="pytorch_mps",
        problem_size=f"N={N_RAYS} rays x {SAMPLES_PER_RAY} samples",
        mean_time_s=mean_time,
        num_runs=TIMED_RUNS,
        speedup_vs_cpu=speedup,
        notes="Apple M1 base, 8GB; correctness OK; full cumprod transmittance, no early exit (same algorithm as numpy baseline)",
    )


if __name__ == "__main__":
    main()
