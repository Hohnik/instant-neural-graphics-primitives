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
        ["pixi", "run", "mojo", str(REPO_ROOT / "src" / "hashenc.mojo")],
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
        raise RuntimeError("src/hashenc.mojo did not print MEAN_TIME_S")

    print(
        f"Mojo (Metal): mean {mean_time * 1000:.4f} ms (internally timed, 10 runs, 2 warmup)"
    )

    numpy_time = None
    results_csv = HERE.parent / "results.csv"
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
        implementation="mojo_metal",
        problem_size="N=1000000 points, 4 levels, table=16384, F=2",
        mean_time_s=mean_time,
        num_runs=10,
        speedup_vs_cpu=speedup,
        notes="Apple M1 base, 8GB; timed internally (kernel dispatch+sync only); correctness checked separately via tests/hashenc/test_hashenc.py (N=1000)",
    )


if __name__ == "__main__":
    main()
