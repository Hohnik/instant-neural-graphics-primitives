import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent.parent / "tests" / "raygen")
)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import CX, CY, FX, FY, HEIGHT, N_RAYS, R_C2W, T_C2W, WIDTH
from record import record

WARMUP_RUNS = 2
TIMED_RUNS = 10


def generate_rays_torch(device):
    ys, xs = torch.meshgrid(
        torch.arange(HEIGHT, dtype=torch.float32, device=device),
        torch.arange(WIDTH, dtype=torch.float32, device=device),
        indexing="ij",
    )
    dirs_cam = torch.stack(
        [
            (xs - CX) / FX,
            -(ys - CY) / FY,
            -torch.ones_like(xs),
        ],
        dim=-1,
    ).reshape(-1, 3)

    r_c2w = torch.from_numpy(R_C2W).to(device)
    t_c2w = torch.from_numpy(T_C2W).to(device)

    dirs_world = dirs_cam @ r_c2w.T
    dirs_world = dirs_world / dirs_world.norm(dim=-1, keepdim=True)
    origins = t_c2w.expand_as(dirs_world)
    return origins, dirs_world


def main():
    device = torch.device("mps")

    for _ in range(WARMUP_RUNS):
        o, d = generate_rays_torch(device)
        torch.mps.synchronize()

    times = []
    for _ in range(TIMED_RUNS):
        t0 = time.perf_counter()
        origins, directions = generate_rays_torch(device)
        torch.mps.synchronize()
        times.append(time.perf_counter() - t0)

    mean_time = sum(times) / len(times)
    print(f"PyTorch (MPS): mean {mean_time * 1000:.3f} ms over {TIMED_RUNS} runs")

    expected = np.load(Path(__file__).resolve().parent / "expected.npz")
    max_abs_diff = max(
        np.max(np.abs(origins.cpu().numpy() - expected["origins"])),
        np.max(np.abs(directions.cpu().numpy() - expected["directions"])),
    )
    print(f"max_abs_diff vs numpy baseline: {max_abs_diff:.3e}")
    assert max_abs_diff < 1e-4, "PyTorch MPS output diverges from numpy baseline"

    numpy_csv_row_time = None
    results_csv = Path(__file__).resolve().parent.parent / "results.csv"
    with results_csv.open() as f:
        for row in csv.DictReader(f):
            if row["phase"] == "phase1_raygen" and row["implementation"] == "numpy_cpu":
                numpy_csv_row_time = float(row["mean_time_s"])
    speedup = (numpy_csv_row_time / mean_time) if numpy_csv_row_time else 0.0

    record(
        phase="phase1_raygen",
        implementation="pytorch_mps",
        problem_size=f"N={N_RAYS} rays ({WIDTH}x{HEIGHT})",
        mean_time_s=mean_time,
        num_runs=TIMED_RUNS,
        speedup_vs_cpu=speedup,
        notes="Apple M1 base, 8GB; correctness OK",
    )


if __name__ == "__main__":
    main()
