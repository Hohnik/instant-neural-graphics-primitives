"""Ad-hoc follow-up to Phase 3: sweep ROWS_PER_THREAD (how many batch rows
each thread processes before the threadgroup's weight load is "paid off")
to find out whether the arbitrary choice of 10 in mlp_fused_fp32.mojo left
performance on the table. THREADS_PER_GROUP is held fixed at 100 (the
value already proven safe in Phase 2) so this isolates the amortization
variable alone.

Not part of the regular bench_*.py convention (doesn't write to
results.csv per-candidate) - prints a table and records only the best
candidate found, with a note explaining the sweep.
"""

import csv
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from record import record

HERE = Path(__file__).resolve().parent
TEMPLATE = (HERE / "mlp_fused_fp32.mojo").read_text()

# All must divide 10_000 (== N_ROWS / THREADS_PER_GROUP) so GROUPS is exact.
CANDIDATES = [5, 10, 20, 50, 100, 200, 500, 1000]


def run_variant(rows_per_thread: int) -> float:
    src = TEMPLATE.replace(
        "comptime ROWS_PER_THREAD = 10", f"comptime ROWS_PER_THREAD = {rows_per_thread}"
    )
    assert f"comptime ROWS_PER_THREAD = {rows_per_thread}" in src

    tmp_path = HERE / f"_sweep_tmp_{rows_per_thread}.mojo"
    tmp_path.write_text(src)
    try:
        result = subprocess.run(
            ["pixi", "run", "mojo", str(tmp_path)],
            cwd=HERE.parent.parent,
            capture_output=True,
            text=True,
            check=True,
        )
    finally:
        tmp_path.unlink()

    for line in result.stdout.splitlines():
        if line.startswith("MEAN_TIME_S"):
            return float(line.split()[1])
    print(result.stdout)
    print(result.stderr)
    raise RuntimeError(
        f"variant rows_per_thread={rows_per_thread} did not print MEAN_TIME_S"
    )


def main():
    results = []
    for rpt in CANDIDATES:
        t = run_variant(rpt)
        rows_per_group = 100 * rpt
        print(
            f"ROWS_PER_THREAD={rpt:5d}  (rows/group={rows_per_group:6d})  mean={t * 1000:8.3f} ms"
        )
        results.append((rpt, t))

    best_rpt, best_t = min(results, key=lambda r: r[1])
    print(f"\nBest: ROWS_PER_THREAD={best_rpt} at {best_t * 1000:.3f} ms")

    numpy_time = None
    results_csv = HERE.parent / "results.csv"
    with results_csv.open() as f:
        for row in csv.DictReader(f):
            if row["phase"] == "phase3_mlp" and row["implementation"] == "numpy_cpu":
                numpy_time = float(row["mean_time_s"])
    speedup = (numpy_time / best_t) if numpy_time else 0.0

    sweep_summary = ", ".join(f"{rpt}:{t * 1000:.1f}ms" for rpt, t in results)
    record(
        phase="phase3_mlp",
        implementation="mojo_fused_rpt_sweep_best",
        problem_size="N=1000000 rows, 32->64->64->4",
        mean_time_s=best_t,
        num_runs=10,
        speedup_vs_cpu=speedup,
        notes=f"Apple M1 base, 8GB; fp32 fused, THREADS_PER_GROUP=100 fixed, swept ROWS_PER_THREAD (amortization ratio) to find the true ceiling of the weight-residency idea; best={best_rpt}; full sweep: {sweep_summary}",
    )


if __name__ == "__main__":
    main()
