import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent.parent / "tests" / "hashenc")
)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import N_POINTS, generate_hash_tables, generate_points, hash_encode_numpy
from record import record

WARMUP_RUNS = 2
TIMED_RUNS = 10


def main():
    hash_tables = generate_hash_tables()
    points = generate_points()

    for _ in range(WARMUP_RUNS):
        hash_encode_numpy(points, hash_tables)

    times = []
    for _ in range(TIMED_RUNS):
        t0 = time.perf_counter()
        output = hash_encode_numpy(points, hash_tables)
        times.append(time.perf_counter() - t0)

    mean_time = sum(times) / len(times)
    print(f"numpy (CPU): mean {mean_time * 1000:.3f} ms over {TIMED_RUNS} runs")

    out_path = Path(__file__).resolve().parent / "expected.npz"
    np.savez(out_path, output=output)
    print(f"saved expected output to {out_path}")

    record(
        phase="phase2_hashenc",
        implementation="numpy_cpu",
        problem_size=f"N={N_POINTS} points, 4 levels, table=16384, F=2",
        mean_time_s=mean_time,
        num_runs=TIMED_RUNS,
        speedup_vs_cpu=1.0,
        notes="Apple M1 base, 8GB",
    )


if __name__ == "__main__":
    main()
