import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "tests" / "mlp"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import (
    HIDDEN_DIM,
    INPUT_DIM,
    N_ROWS,
    OUTPUT_DIM,
    generate_input,
    generate_weights,
    mlp_forward_numpy,
)
from record import record

WARMUP_RUNS = 2
TIMED_RUNS = 10


def main():
    weights = generate_weights()
    x = generate_input()

    for _ in range(WARMUP_RUNS):
        mlp_forward_numpy(x, weights)

    times = []
    for _ in range(TIMED_RUNS):
        t0 = time.perf_counter()
        output = mlp_forward_numpy(x, weights)
        times.append(time.perf_counter() - t0)

    mean_time = sum(times) / len(times)
    print(f"numpy (CPU): mean {mean_time * 1000:.3f} ms over {TIMED_RUNS} runs")

    out_path = Path(__file__).resolve().parent / "expected.npz"
    np.savez(out_path, output=output)
    print(f"saved expected output to {out_path}")

    record(
        phase="phase3_mlp",
        implementation="numpy_cpu",
        problem_size=f"N={N_ROWS} rows, {INPUT_DIM}->{HIDDEN_DIM}->{HIDDEN_DIM}->{OUTPUT_DIM}",
        mean_time_s=mean_time,
        num_runs=TIMED_RUNS,
        speedup_vs_cpu=1.0,
        notes="Apple M1 base, 8GB",
    )


if __name__ == "__main__":
    main()
