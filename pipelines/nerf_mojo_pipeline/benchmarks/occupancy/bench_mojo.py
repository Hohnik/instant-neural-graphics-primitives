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
        ["pixi", "run", "mojo", str(REPO_ROOT / "src" / "occupancy.mojo")],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    mean_time = None
    evaluated_fraction = None
    for line in result.stdout.splitlines():
        if line.startswith("MEAN_TIME_S"):
            mean_time = float(line.split()[1])
        if line.startswith("MEAN_EVALUATED_FRACTION"):
            evaluated_fraction = float(line.split()[1])
    if mean_time is None:
        print(result.stdout)
        print(result.stderr)
        raise RuntimeError("src/occupancy.mojo did not print MEAN_TIME_S")

    print(
        f"Mojo (Metal): mean {mean_time * 1000:.4f} ms; "
        f"{evaluated_fraction:.2%} of candidate samples actually evaluated"
    )

    numpy_time = None
    results_csv = HERE.parent / "results.csv"
    with results_csv.open() as f:
        for row in csv.DictReader(f):
            if (
                row["phase"] == "phase5_occupancy"
                and row["implementation"] == "numpy_cpu"
            ):
                numpy_time = float(row["mean_time_s"])
    speedup = (numpy_time / mean_time) if numpy_time else 0.0

    record(
        phase="phase5_occupancy",
        implementation="mojo_metal",
        problem_size="N=49152 rays x 1024 candidate samples (real occupancy grid + real camera)",
        mean_time_s=mean_time,
        num_runs=5,
        speedup_vs_cpu=speedup,
        notes=(
            f"Apple M1 base, 8GB; one thread per ray, 128 threads/group, skips unoccupied "
            f"candidates entirely (only {evaluated_fraction:.1%} actually evaluated) + early "
            f"transmittance termination; correctness checked separately via tests/occupancy/test_occupancy.py (N=128)"
        ),
    )


if __name__ == "__main__":
    main()
