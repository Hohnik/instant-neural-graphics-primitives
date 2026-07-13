import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent.parent / "tests" / "occupancy")
)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import MAX_SAMPLES, N_RAYS, generate_rays, load_camera, load_occupancy_grid
from record import record

WARMUP_RUNS = 1
TIMED_RUNS = 3


def occupancy_lookup_torch(points, resolution, aabbs_t, binaries_t, device):
    n = points.shape[0]
    occupied = torch.zeros(n, dtype=torch.bool, device=device)
    resolved = torch.zeros(n, dtype=torch.bool, device=device)
    res = int(resolution[0])
    for level in range(aabbs_t.shape[0]):
        lo = aabbs_t[level, :3]
        hi = aabbs_t[level, 3:]
        inside = torch.all((points >= lo) & (points < hi), dim=-1) & ~resolved
        if not torch.any(inside):
            continue
        norm = (points[inside] - lo) / (hi - lo)
        idx = torch.clamp((norm * res).to(torch.int64), 0, res - 1)
        occupied[inside] = binaries_t[level, idx[:, 0], idx[:, 1], idx[:, 2]]
        resolved |= inside
    return occupied


def march_composite_torch(
    origins,
    directions,
    resolution,
    aabbs_t,
    binaries_t,
    device,
    max_samples=MAX_SAMPLES,
):
    lo = aabbs_t[-1, :3]
    hi = aabbs_t[-1, 3:]
    inv_d = 1.0 / torch.where(
        directions == 0, torch.full_like(directions, 1e-8), directions
    )
    t0 = (lo - origins) * inv_d
    t1 = (hi - origins) * inv_d
    t_min = torch.minimum(t0, t1)
    t_max = torch.maximum(t0, t1)
    t_near = torch.clamp(torch.amax(t_min, dim=-1), min=0.0)
    t_far = torch.amin(t_max, dim=-1)
    step = (t_far - t_near) / max_samples

    n = origins.shape[0]
    T = torch.ones(n, dtype=torch.float32, device=device)
    color = torch.zeros((n, 3), dtype=torch.float32, device=device)

    for s in range(max_samples):
        t = t_near + (s + 0.5) * step
        points = origins + directions * t.unsqueeze(-1)
        occ = occupancy_lookup_torch(
            points, resolution, aabbs_t, binaries_t, device
        ).to(torch.float32)

        r2 = torch.sum(points * points, dim=-1)
        sigma = 4.0 * torch.exp(-r2 * 2.0)
        rgb = 0.5 + 0.5 * torch.sin(points * 5.0)

        alpha = (1.0 - torch.exp(-sigma * step)) * occ
        weight = T * alpha
        color = color + weight.unsqueeze(-1) * rgb
        T = T * (1.0 - alpha)

    return color


def main():
    device = torch.device("mps")

    resolution, aabbs, binaries = load_occupancy_grid()
    c2w, fx, fy, cx, cy = load_camera(0)
    origins_np, directions_np = generate_rays(c2w, fx, fy, cx, cy)

    origins = torch.from_numpy(origins_np).to(device)
    directions = torch.from_numpy(directions_np).to(device)
    aabbs_t = torch.from_numpy(aabbs).to(device)
    binaries_t = torch.from_numpy(binaries).to(device)

    for _ in range(WARMUP_RUNS):
        march_composite_torch(
            origins, directions, resolution, aabbs_t, binaries_t, device
        )
        torch.mps.synchronize()

    times = []
    for _ in range(TIMED_RUNS):
        t0 = time.perf_counter()
        color = march_composite_torch(
            origins, directions, resolution, aabbs_t, binaries_t, device
        )
        torch.mps.synchronize()
        times.append(time.perf_counter() - t0)

    mean_time = sum(times) / len(times)
    print(f"PyTorch (MPS): mean {mean_time * 1000:.3f} ms over {TIMED_RUNS} runs")

    expected = np.load(Path(__file__).resolve().parent / "expected.npz")["color"]
    max_abs_diff = np.max(np.abs(color.cpu().numpy() - expected))
    print(f"max_abs_diff vs numpy baseline: {max_abs_diff:.3e}")
    assert max_abs_diff < 1e-3, "PyTorch MPS output diverges from numpy baseline"

    numpy_time = None
    results_csv = Path(__file__).resolve().parent.parent / "results.csv"
    with results_csv.open() as f:
        for row in csv.DictReader(f):
            if (
                row["phase"] == "phase5_occupancy"
                and row["implementation"] == "numpy_cpu"
            ):
                numpy_time = float(row["mean_time_s"])
    speedup = (numpy_time / mean_time) if numpy_time else 0.0

    record(
        phase="phase5_occupancy",
        implementation="pytorch_mps",
        problem_size=f"N={N_RAYS} rays x {MAX_SAMPLES} candidate samples (real occupancy grid + real camera)",
        mean_time_s=mean_time,
        num_runs=TIMED_RUNS,
        speedup_vs_cpu=speedup,
        notes="Apple M1 base, 8GB; correctness OK; masks unoccupied samples (same algorithm as numpy baseline)",
    )


if __name__ == "__main__":
    main()
