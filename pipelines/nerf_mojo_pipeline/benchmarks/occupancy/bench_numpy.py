import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent.parent / "tests" / "occupancy")
)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import (
    MAX_SAMPLES,
    N_RAYS,
    generate_rays,
    load_camera,
    load_occupancy_grid,
    march_composite_numpy,
)
from record import record

WARMUP_RUNS = 1
TIMED_RUNS = (
    3  # this stage is expensive per-run (1024-step python loop); fewer repeats is fine
)


def main():
    resolution, aabbs, binaries = load_occupancy_grid()
    c2w, fx, fy, cx, cy = load_camera(0)
    origins, directions = generate_rays(c2w, fx, fy, cx, cy)

    for _ in range(WARMUP_RUNS):
        march_composite_numpy(origins, directions, resolution, aabbs, binaries)

    times = []
    for _ in range(TIMED_RUNS):
        t0 = time.perf_counter()
        color = march_composite_numpy(origins, directions, resolution, aabbs, binaries)
        times.append(time.perf_counter() - t0)

    mean_time = sum(times) / len(times)
    print(f"numpy (CPU): mean {mean_time * 1000:.3f} ms over {TIMED_RUNS} runs")

    out_path = Path(__file__).resolve().parent / "expected.npz"
    np.savez(out_path, color=color)
    print(f"saved expected output to {out_path}")

    record(
        phase="phase5_occupancy",
        implementation="numpy_cpu",
        problem_size=f"N={N_RAYS} rays x {MAX_SAMPLES} candidate samples (real occupancy grid + real camera)",
        mean_time_s=mean_time,
        num_runs=TIMED_RUNS,
        speedup_vs_cpu=1.0,
        notes="Apple M1 base, 8GB; masks unoccupied samples (can't skip compute in a vectorized batch)",
    )


if __name__ == "__main__":
    main()
