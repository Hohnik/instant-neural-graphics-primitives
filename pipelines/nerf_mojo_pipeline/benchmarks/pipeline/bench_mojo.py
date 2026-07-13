import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from record import record

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent


def main():
    result = subprocess.run(
        ["pixi", "run", "mojo", str(REPO_ROOT / "src" / "pipeline.mojo")],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    mean_all = None
    mean_per_frame = None
    for line in result.stdout.splitlines():
        if line.startswith("MEAN_TIME_S_ALL_FRAMES"):
            mean_all = float(line.split()[1])
        if line.startswith("MEAN_TIME_S_PER_FRAME"):
            mean_per_frame = float(line.split()[1])
    if mean_all is None:
        print(result.stdout)
        print(result.stderr)
        raise RuntimeError("src/pipeline.mojo did not print MEAN_TIME_S_ALL_FRAMES")

    print(
        f"Mojo (Metal), 17 real frames: {mean_all:.3f}s total, {mean_per_frame * 1000:.1f}ms/frame"
    )

    record(
        phase="phase6_pipeline",
        implementation="mojo_metal",
        problem_size="17 real camera frames x 400x300 rays x 1024 candidate samples",
        mean_time_s=mean_per_frame,
        num_runs=3,
        speedup_vs_cpu=float(
            "nan"
        ),  # integration test, not a new algorithm - no baseline to compare against
        notes=(
            f"Apple M1 base, 8GB; real poses + real occupancy grid, placeholder sigma/rgb "
            f"(tinycudann packed weights not safely extractable, see MOJO_NGP_PLAN.md SS7); "
            f"{mean_all:.2f}s for all 17 frames in one dispatch, {mean_per_frame * 1000:.1f}ms/frame average; "
            f"no CPU/MPS baseline recorded for this phase (integration test, not a new algorithm - "
            f"see Phase 5 for the per-algorithm comparison)"
        ),
    )


if __name__ == "__main__":
    main()
