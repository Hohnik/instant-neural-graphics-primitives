import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent.parent / "tests" / "hashenc")
)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import (
    FEATURE_DIM,
    IS_DENSE,
    N_LEVELS,
    N_POINTS,
    PRIME2,
    PRIME3,
    RESOLUTIONS,
    TABLE_SIZE,
    generate_hash_tables,
    generate_points,
)
from record import record

WARMUP_RUNS = 2
TIMED_RUNS = 10
MASK32 = (1 << 32) - 1


def hash_index_torch(ci, cj, ck):
    # Emulate numpy's uint32 wraparound with masked int64 arithmetic.
    ci_u = ci & MASK32
    cj_u = (cj * int(PRIME2)) & MASK32
    ck_u = (ck * int(PRIME3)) & MASK32
    h = ci_u ^ cj_u ^ ck_u
    return h % TABLE_SIZE


def hash_encode_torch(points, hash_tables_t, device):
    n = points.shape[0]
    outputs = []
    for level in range(N_LEVELS):
        res = RESOLUTIONS[level]
        table = hash_tables_t[level]

        scaled = points * res
        ijk0 = torch.floor(scaled).to(torch.int64)
        ijk0 = torch.clamp(ijk0, 0, res - 1)
        frac = scaled - ijk0.to(torch.float32)

        feature = torch.zeros((n, FEATURE_DIM), dtype=torch.float32, device=device)
        for corner in range(8):
            dx = corner & 1
            dy = (corner >> 1) & 1
            dz = (corner >> 2) & 1

            ci = ijk0[:, 0] + dx
            cj = ijk0[:, 1] + dy
            ck = ijk0[:, 2] + dz

            if IS_DENSE[level]:
                idx = ci + cj * (res + 1) + ck * (res + 1) * (res + 1)
            else:
                idx = hash_index_torch(ci, cj, ck)

            wx = frac[:, 0] if dx == 1 else (1.0 - frac[:, 0])
            wy = frac[:, 1] if dy == 1 else (1.0 - frac[:, 1])
            wz = frac[:, 2] if dz == 1 else (1.0 - frac[:, 2])
            weight = (wx * wy * wz).to(torch.float32)

            feature = feature + weight.unsqueeze(-1) * table[idx]
        outputs.append(feature)
    return torch.cat(outputs, dim=1)


def main():
    device = torch.device("mps")

    hash_tables_np = generate_hash_tables()
    points_np = generate_points()

    hash_tables_t = torch.from_numpy(hash_tables_np).to(device)
    points_t = torch.from_numpy(points_np).to(device)

    for _ in range(WARMUP_RUNS):
        hash_encode_torch(points_t, hash_tables_t, device)
        torch.mps.synchronize()

    times = []
    for _ in range(TIMED_RUNS):
        t0 = time.perf_counter()
        output = hash_encode_torch(points_t, hash_tables_t, device)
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
            if (
                row["phase"] == "phase2_hashenc"
                and row["implementation"] == "numpy_cpu"
            ):
                numpy_time = float(row["mean_time_s"])
    speedup = (numpy_time / mean_time) if numpy_time else 0.0

    record(
        phase="phase2_hashenc",
        implementation="pytorch_mps",
        problem_size=f"N={N_POINTS} points, 4 levels, table=16384, F=2",
        mean_time_s=mean_time,
        num_runs=TIMED_RUNS,
        speedup_vs_cpu=speedup,
        notes="Apple M1 base, 8GB; correctness OK",
    )


if __name__ == "__main__":
    main()
