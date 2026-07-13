"""Benchmarks any MLP variant by path: the shipped implementation
(../../src/mlp.mojo, the fused+fp16 winner) or one of the comparison
variants kept alongside this script (mlp_naive.mojo, mlp_fused_fp32.mojo,
mlp_fused_fp32_padded.mojo) that Phase 3's decision gate was based on -
see MOJO_NGP_PLAN.md SS7 Phase 3 for the full naive-vs-fused writeup.

Usage: pixi run python3 benchmarks/mlp/bench_mojo.py [mojo_path] [impl_name] [notes]
Defaults to benchmarking the shipped src/mlp.mojo implementation.
"""

import csv
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from record import record

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent


def main(mojo_path=None, impl_name="mojo_metal", notes_suffix=""):
    mojo_path = Path(mojo_path) if mojo_path else REPO_ROOT / "src" / "mlp.mojo"

    result = subprocess.run(
        ["pixi", "run", "mojo", str(mojo_path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    mean_time = None
    for line in result.stdout.splitlines():
        if line.startswith("MEAN_TIME_S"):
            mean_time = float(line.split()[1])
    if mean_time is None:
        print(result.stdout)
        print(result.stderr)
        raise RuntimeError(f"{mojo_path} did not print MEAN_TIME_S")

    print(
        f"{impl_name} (Metal): mean {mean_time * 1000:.4f} ms (internally timed, 10 runs, 2 warmup)"
    )

    numpy_time = None
    results_csv = HERE.parent / "results.csv"
    with results_csv.open() as f:
        for row in csv.DictReader(f):
            if row["phase"] == "phase3_mlp" and row["implementation"] == "numpy_cpu":
                numpy_time = float(row["mean_time_s"])
    speedup = (numpy_time / mean_time) if numpy_time else 0.0

    record(
        phase="phase3_mlp",
        implementation=impl_name,
        problem_size="N=1000000 rows, 32->64->64->4",
        mean_time_s=mean_time,
        num_runs=10,
        speedup_vs_cpu=speedup,
        notes=f"Apple M1 base, 8GB; correctness checked separately (N=1000){notes_suffix}",
    )


if __name__ == "__main__":
    args = sys.argv[1:]
    main(*args)
