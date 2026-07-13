# nerf-mojo-pipeline

Local, offline instant-ngp renderer built on Mojo/Metal, running on Apple
Silicon GPUs instead of a rented NVIDIA cloud GPU. Companion project to
`nerf_render_pipeline` (which trains the model on Modal); this repo only
replaces the render step, and is a research/learning project on what
translates from CUDA to Metal and what doesn't.

**Start here:** [`MOJO_NGP_PLAN.md`](MOJO_NGP_PLAN.md) is the full design
doc — goals, non-goals, research findings on Mojo's Apple GPU backend,
every phase's toy-example benchmark results, and the reasoning behind
every design decision. This README is just setup + a map of the code.

## Setup

```sh
pixi install
```

Requires macOS 15+, Xcode 16+, and Apple Silicon (see `MOJO_NGP_PLAN.md` §4
for the exact versions this was built and verified against).

## Repository layout

| Directory | Contents |
|---|---|
| `src/` | The six shipped kernel implementations — one Mojo file per pipeline stage (ray generation, hash encoding, MLP forward pass, volume compositing, occupancy-grid marching, multi-frame pipeline). Each is a complete, runnable Mojo program with internal timing. |
| `tests/<phase>/` | Correctness checks: a shared problem definition + numpy reference (`common.py`), fixture generation (`gen_data.py`), and a small-scale Mojo kernel + Python driver that compares Mojo's output against numpy. |
| `benchmarks/<phase>/` | CPU (numpy) / GPU-framework (PyTorch MPS) / Mojo performance comparisons, recorded to `benchmarks/results.csv`. Also holds comparison variants that lost a decision gate (e.g. `benchmarks/mlp/`'s naive and unpadded/padded fp32 variants) — kept for reproducibility of the plan doc's numbers, not because they're used going forward. |
| `scripts/` | One-off utilities: extracting real data from a trained checkpoint (`extract_checkpoint.py`), generating a multi-frame real-camera ray batch (`generate_frame_rays.py`, `frames.py`), and saving rendered output as PNGs (`save_frames.py`). |
| `data/` | Generated/extracted fixture data (gitignored — regenerate via the scripts above). |
| `renders/` | Rendered PNG output (gitignored — regenerate via `scripts/save_frames.py`). |

## Running things

```sh
# correctness check for one stage
pixi run python3 tests/raygen/test_raygen.py

# regenerate a stage's benchmark fixtures, then benchmark it
pixi run python3 tests/hashenc/gen_data.py
pixi run python3 benchmarks/hashenc/bench_numpy.py
pixi run python3 benchmarks/hashenc/bench_torch_mps.py
pixi run python3 benchmarks/hashenc/bench_mojo.py

# run a shipped kernel directly
pixi run mojo src/composite.mojo
```

Phases 5/6 (occupancy grid, real pipeline integration) need real data
pulled from a trained checkpoint first — see `scripts/extract_checkpoint.py`
and `MOJO_NGP_PLAN.md` §7 Phase 5 for how that was obtained without
spending additional Modal GPU time.
