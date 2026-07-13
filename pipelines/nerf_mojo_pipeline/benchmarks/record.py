"""Shared helper for appending a benchmark result row to bench/results.csv.

Usage from a toy example's driver script:

    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "bench"))
    from record import record

    record(
        phase="phase1_raygen",
        implementation="numpy_cpu",
        problem_size="N=1048576 rays",
        mean_time_s=0.0123,
        num_runs=10,
        speedup_vs_cpu=1.0,
        notes="M1 8GB",
    )
"""

import csv
import datetime
from pathlib import Path

RESULTS_CSV = Path(__file__).resolve().parent / "results.csv"

FIELDS = [
    "phase",
    "implementation",
    "problem_size",
    "mean_time_s",
    "num_runs",
    "speedup_vs_cpu",
    "timestamp",
    "notes",
]


def record(
    phase: str,
    implementation: str,
    problem_size: str,
    mean_time_s: float,
    num_runs: int,
    speedup_vs_cpu: float,
    notes: str = "",
) -> None:
    row = {
        "phase": phase,
        "implementation": implementation,
        "problem_size": problem_size,
        "mean_time_s": f"{mean_time_s:.6f}",
        "num_runs": num_runs,
        "speedup_vs_cpu": f"{speedup_vs_cpu:.3f}",
        "timestamp": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "notes": notes,
    }
    is_new = not RESULTS_CSV.exists() or RESULTS_CSV.stat().st_size == 0
    with RESULTS_CSV.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)
