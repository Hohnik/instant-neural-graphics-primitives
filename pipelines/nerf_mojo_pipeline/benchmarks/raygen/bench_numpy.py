import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent.parent / "tests" / "raygen")
)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import HEIGHT, N_RAYS, WIDTH, generate_rays_numpy
from record import record

WARMUP_RUNS = 2
TIMED_RUNS = 10


def main():
    for _ in range(WARMUP_RUNS):
        generate_rays_numpy()

    times = []
    for _ in range(TIMED_RUNS):
        t0 = time.perf_counter()
        origins, directions = generate_rays_numpy()
        times.append(time.perf_counter() - t0)

    mean_time = sum(times) / len(times)
    print(f"numpy (CPU): mean {mean_time * 1000:.3f} ms over {TIMED_RUNS} runs")

    out_path = Path(__file__).resolve().parent / "expected.npz"
    np.savez(out_path, origins=origins, directions=directions)
    print(f"saved expected output to {out_path}")

    record(
        phase="phase1_raygen",
        implementation="numpy_cpu",
        problem_size=f"N={N_RAYS} rays ({WIDTH}x{HEIGHT})",
        mean_time_s=mean_time,
        num_runs=TIMED_RUNS,
        speedup_vs_cpu=1.0,
        notes="Apple M1 base, 8GB",
    )


if __name__ == "__main__":
    main()
