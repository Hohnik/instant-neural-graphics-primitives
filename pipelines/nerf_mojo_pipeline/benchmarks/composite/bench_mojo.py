import csv
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from record import record

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent


def main():
    result = subprocess.run(
        ["pixi", "run", "mojo", str(REPO_ROOT / "src" / "composite.mojo")],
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
        raise RuntimeError("src/composite.mojo did not print MEAN_TIME_S")

    print(
        f"Mojo (Metal): mean {mean_time * 1000:.4f} ms (internally timed, 10 runs, 2 warmup)"
    )

    numpy_time = None
    results_csv = HERE.parent / "results.csv"
    with results_csv.open() as f:
        for row in csv.DictReader(f):
            if (
                row["phase"] == "phase4_composite"
                and row["implementation"] == "numpy_cpu"
            ):
                numpy_time = float(row["mean_time_s"])
    speedup = (numpy_time / mean_time) if numpy_time else 0.0

    record(
        phase="phase4_composite",
        implementation="mojo_metal",
        problem_size="N=100000 rays x 128 samples",
        mean_time_s=mean_time,
        num_runs=10,
        speedup_vs_cpu=speedup,
        notes="Apple M1 base, 8GB; one thread per ray, 100 threads/group, sequential loop with early termination (T<1e-4); correctness checked separately via tests/composite/test_composite.py (N=1000)",
    )


if __name__ == "__main__":
    main()
