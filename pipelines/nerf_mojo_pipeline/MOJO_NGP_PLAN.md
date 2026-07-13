# Local Mojo/Metal NeRF Renderer — Plan & Research Report

Status: All phases complete (0-6). Repo cleanup/restructure in progress — see git log for final state.
Target hardware: Apple Silicon M1 (Metal GPU backend)
Author context: niklaslhohn@gmail.com, 2026-07-13

## 1. Goal

Build a local, offline instant-ngp **renderer** (inference only, no training) that
runs on the Mac's own GPU via Mojo/Metal, as an alternative to the current
pipeline (`render.py`), which trains and renders instant-ngp via nerfstudio +
tiny-cuda-nn on a rented Modal A100 in the cloud.

Training stays on Modal (CUDA/tiny-cuda-nn is the right tool there). This
project only replaces the **render step**: take the trained multiresolution
hash-grid + tiny-MLP weights produced by the existing pipeline and render new
camera paths locally, on-device, with GPU acceleration.

## 2. Non-Goals / Design Principles

- **This is not a CUDA→Mojo translation project.** tiny-cuda-nn's fused MLP
  kernel is built on NVIDIA-specific primitives (`wmma`/`mma.sync` tensor-core
  instructions, warp-shuffle ops, template-specialized shared-memory tiling
  tuned for Ampere/Turing bank widths). None of that has a 1:1 Metal
  equivalent. The CUDA source is a *reference for what invariants must hold*
  (e.g. "keep weights resident, never round-trip activations through global
  memory"), not code to port line-by-line. Where a kernel's speed comes from
  an Apple-GPU-appropriate mechanism instead (see §6), we design that
  mechanism fresh rather than imitating the CUDA implementation.
- **Always read the actual CUDA source before designing the Metal
  equivalent — but decide from what Metal/Mojo can actually do, not from a
  1:1 write-down of the CUDA code.** Don't design from memory or from a
  general description of "how fused MLP kernels work" — clone the real
  `tiny-cuda-nn` source (e.g. to `/tmp`, not vendored into this repo) and
  read the actual kernel before implementing each Phase 3+ variant. The
  source is used two ways, and these must not be conflated:
  1. **Extract the portable *technique*, independent of the NVIDIA-specific
     instruction that implements it.** E.g. `fully_fused_mlp.cu` processes
     `16 * N_ITERS` batch rows per threadblock with weights loaded into
     registers once and reused across all of them, pads shared-memory row
     stride by a `SKEW` constant to dodge bank conflicts, and moves data in
     wide vector chunks (`int4` = 8 fp16 at once) instead of scalar loops.
     None of those three things require a tensor core — they are general
     GPU memory-hierarchy tricks and should be *tried* on Metal.
  2. **Reject whatever only exists because of NVIDIA-specific hardware/API**
     (`wmma` fragments, warp-shuffle intrinsics, the specific `SKEW=8` /
     16×16×16 tile-size constants tuned for Ampere/Turing bank widths and
     tensor-core dimensions). These get reimplemented as "the Metal-native
     way to do the same job" (e.g. SIMD-group cooperative dot products
     instead of `wmma::mma_sync`), or dropped if Metal/Apple-GPU has no
     equivalent mechanism at all (e.g. there is no dedicated matrix
     hardware on M1–M4 to target, see §4) — never transliterated as-is and
     never skipped just because "CUDA doesn't need it here" without
     checking whether Metal's constraints actually differ.
  In short: read the implementation for ideas and invariants, then make
  every design call by asking "is this possible / worthwhile on Metal
  specifically," not by asking "what did the CUDA code do here."
- **YAGNI, toy-example-first.** No component gets built directly into the
  full pipeline. Every kernel type gets a minimal, isolated toy example first,
  proven correct and benchmarked, before it is allowed anywhere near real
  scene data. If a toy benchmark doesn't show a worthwhile speedup, we stop
  there instead of building the next layer on top of it.
- **Every toy example is benchmarked against a CPU baseline (numpy) and an
  existing-framework GPU baseline (PyTorch `mps` backend)**, not just eyeballed.
  Numbers get written down (see §9) so the comparison is explicit, not assumed.
- No occupancy-grid empty-space skipping, no training path, no
  multi-resolution level-of-detail switching, no viewer/UI in v1. Add only if
  a later phase proves the basic pipeline works and is worth extending.

## 3. Background: Current Pipeline

`render.py` (Modal, CUDA A100):
1. `ns-process-data` — COLMAP pose estimation from `./photos`
2. `ns-train instant-ngp` — trains hash-grid + MLP via nerfstudio/tiny-cuda-nn
3. `ns-render interpolate` — renders an interpolated camera path to `.mp4`

This plan adds a **local step 4**: given the trained model's exported weights
(hash tables + MLP weights, small — a few MB), render new frames on-device
without needing Modal for anything but training.

## 4. Research Findings: Mojo on Apple Silicon (M1) GPU

Summarized from live research (2026-07-13); see §12 for sources.

**Timeline / maturity**
- Initial Mojo GPU kernel programming on Apple Silicon landed in nightlies
  ~Sept 2025 (macOS 15+, Xcode 16+ required), covering GPU puzzles 1–15.
- Formalized in platform release 25.6 (Mojo GPU puzzles 1–7 usable on Mac).
- MAX graph compilation on Apple GPUs: release 26.1.
- Full MAX model execution on Apple GPUs (M1–M5): release 26.4.
- Overall: **real, but young**. Far less real-world Mojo GPU kernel code in
  the wild than CUDA; API has changed release to release.

**Confirmed available and usable today**
- `DeviceContext(api="metal")` — Mojo's device/kernel-launch abstraction
  explicitly supports Metal as a first-class backend, same as `"cuda"`/`"hip"`.
- Threadgroup (shared) memory + cooperative tiling: Mojo's official GPU
  Puzzles #16 (tiled matmul) and #23 (memory-efficient tiled processing) use
  the `LayoutTensor` + `tile()` + `barrier()` pattern and are confirmed to run
  on Apple Silicon via the Metal backend. This is the exact mechanism needed
  for "load weights into shared memory once, reuse across a batch."
- SIMD-group width on Apple GPU is 32, matching CUDA's warp width — so
  cooperative reduction patterns (e.g. cooperative dot-product across 32
  threads) translate conceptually without change.

**Confirmed NOT available / hardware constraint (important)**
- Apple GPUs on **M1 through M4 have no dedicated matrix-multiply hardware at
  all** — every matmul runs on the same generic FP32 ALUs used for graphics.
  `simdgroup_matrix` (Metal's closest thing to `wmma`) only improves register
  pressure/ALU utilization on that generic hardware; it is not separate
  tensor-core silicon.
- The **M5** is the first Apple GPU generation with dedicated matrix hardware
  (Apple's equivalent of NVIDIA's Pascal→Volta jump). Apple's software path
  for it (Metal 4 Tensor APIs / Metal Performance Primitives) is brand new as
  of 2026, and there is no confirmed evidence Mojo's Apple backend exposes it
  yet.
- Practical implication for **M1 specifically**: there is no tensor-core-style
  matmul path to target at all, confirmed or otherwise — the hardware doesn't
  have one. The design in §6 (shared-memory residency + SIMD-group
  cooperative dot products on generic ALUs) is not a fallback pending better
  Mojo support; it is at/near the hardware ceiling for M1.

## 5. Expected Speedup vs. CPU (per pipeline stage, order-of-magnitude estimates)

| Stage | CPU bottleneck | Expected GPU speedup | Confidence |
|---|---|---|---|
| Ray generation | Trivial regardless | ~5–10x | high, but irrelevant (µs-scale) |
| Ray–AABB bounds | Trivial regardless | ~5–10x | high, irrelevant |
| Point sampling along rays | Millions of elementwise ops, no dependencies | ~30–80x | medium |
| Hash encoding (gather + trilinear interp) | Random-access gather, cache-miss-bound on CPU | **~50–100x+** (biggest win) | medium |
| Tiny MLP, naive (per-layer kernels) | numpy/BLAS GEMM is already decent on CPU | ~5–20x estimated; **measured 1.01x** | **measured (Phase 3): estimate was too optimistic** |
| Tiny MLP, fused (shared-memory resident weights) | same baseline | potentially higher than naive; **measured 2.67x (fp32) / 4.82x (fp16)** | **measured (Phase 3)** — see §7 Phase 3 and §9 for the full naive-vs-fused breakdown |
| Volume compositing (alpha blend along ray) | Sequential per ray, parallel across rays | ~20–50x estimated; **measured 41.0x** | **measured (Phase 4)** |

These are estimates from first principles, not measurements. §9 replaces them
with real numbers as each phase completes.

## 6. Redesign Concept: Fused MLP Without Tensor Cores

The value of tiny-cuda-nn's fused kernel is *not* fundamentally "uses tensor
cores" — it's "eliminates redundant global-memory traffic by keeping weights
and activations resident on-chip for the whole forward pass." That mechanism
is hardware-portable even where `wmma` isn't.

**This section used to be written from general knowledge of how fused MLP
kernels work. It has since been grounded by actually cloning tiny-cuda-nn
(`git clone https://github.com/NVlabs/tiny-cuda-nn /tmp/tiny-cuda-nn`, not
vendored into this repo) and reading `src/fully_fused_mlp.cu` (900 lines) +
`include/tiny-cuda-nn/networks/fully_fused_mlp.h` line by line — per the
principle in §2, every claim below is now either "confirmed in the real
source, and the technique is portable" or "confirmed in the real source, but
rejected/reworked because it's NVIDIA-specific."**

**Techniques confirmed in the real source and adopted (portable, no tensor
core required):**

1. **Row-chunking with weights loaded once per threadblock, reused across
   many rows.** The real kernel doesn't process one sample per thread — each
   threadblock handles `16 * N_ITERS` batch rows (`N_ITERS = 8` when
   `WIDTH < 256`, `2` when `WIDTH >= 256` — chosen at compile time to keep
   register pressure sane), loading the layer's weights into registers/
   fragments *once* and reusing them for every row in that chunk before the
   block moves to the next chunk. Concretely, this is *why* the Phase 2
   silent-failure bug happened (§7 Phase 2 notes): we ran one thread per
   point with no row-chunking, and one particular launch config (1000
   threads, one block) blew a register/threadgroup limit. Real tiny-cuda-nn
   sidesteps this by keeping thread count per block small and fixed,
   independent of total batch size, and giving each thread more *sequential*
   work (more rows) instead of more *parallel* threads. Phase 3's design
   adopts this: pick a small, fixed threadgroup size, and have each
   threadgroup loop over multiple row-chunks of the batch, not launch one
   gigantic threadgroup per batch.
2. **Shared/threadgroup-memory row padding to dodge bank conflicts.** The
   real kernel pads every shared-memory row's stride by a `SKEW` constant
   (`8` halfs when `WIDTH % 16 == 0`) so the stride isn't a clean power of
   2 that aliases across memory banks. The *technique* (pad the row stride
   by a small constant, empirically tuned) is general to any GPU with
   banked local/shared memory; the *specific constant* (`8`, tuned for
   Ampere/Turing's bank width) is not. Phase 3 applies the technique with a
   Metal-appropriate constant, found empirically (Apple's threadgroup-memory
   bank geometry is undocumented) rather than assumed to be the same `8`.
3. **Wide vectorized loads/stores instead of scalar element loops.** The
   real kernel moves data via `int4` (128-bit / 8×fp16) loads/stores, not
   element-by-element. Our Phase 1/2 Mojo kernels currently copy
   element-by-element on the host-to-device staging path — this is an
   untested opportunity, not yet adopted. Phase 3 will probe whether Mojo's
   Metal backend exposes a vector load/store type (e.g. via `LayoutTensor`
   or a SIMD vector type) before assuming this is available, per §2's rule
   of testing what Metal can do rather than assuming CUDA's version ports
   as-is.
4. **fp16 storage for weights/activations.** Separate from tensor-core
   eligibility, this halves memory traffic and, on many GPUs including
   Apple's, roughly doubles ALU throughput vs fp32. This is adopted as a
   pure bandwidth/register-pressure trick, decoupled from the tensor-core
   question entirely.
5. **Deliberately not fusing every case.** The real code only routes through
   the fully-fused kernel when the output width is a clean multiple of 16;
   wider outputs fall back to a separate CUTLASS matmul rather than
   contorting the fused kernel to handle every shape. This validates Phase
   3's own naive-vs-fused decision gate (§7) — the plan is to fuse where it
   measurably helps and fall back where it doesn't, not to force one fused
   kernel to cover every case.

**Techniques confirmed in the real source and explicitly rejected/reworked
(NVIDIA-specific, no Metal equivalent to port 1:1):**

- `wmma::fragment` / `wmma::load_matrix_sync` / `wmma::mma_sync` tensor-core
  ops — no dedicated matrix hardware exists on M1–M4 (§4), so there is
  nothing to call these *into*. Reworked as SIMD-group cooperative dot
  products on the generic ALUs instead (Metal's `simdgroup_matrix` on
  M1–M4 only optimizes register use on those same generic ALUs — it is not
  separate silicon — so it's a minor variant of the same "no tensor cores"
  reality, not a way around it).
- Warp-shuffle-based reductions specific to CUDA's warp model — reworked
  using Metal SIMD-group reduction/shuffle intrinsics, which exist and
  match the same 32-wide execution width, but are a different API surface
  that needs to be probed for its actual Mojo-exposed names rather than
  assumed to match CUDA's.
- The exact `16×16×16` tile size and `SKEW=8` constant — these are tuned
  for Ampere/Turing tensor-core dimensions and shared-memory bank width
  specifically; Phase 3 picks its own tile size and padding constant based
  on what's measured to work well on Apple's (undocumented) threadgroup
  memory geometry, not copied from the CUDA constants.

**Revised redesign concept incorporating the above (still validated
empirically by Phase 3 (§7) before it's trusted, not assumed correct just
because it's grounded in the real source):**

1. Threadgroups are sized small and fixed (independent of total batch size);
   each threadgroup loads the layer's weights into threadgroup memory once,
   via a `barrier()`-synced cooperative load, then loops over several
   row-chunks of the batch, reusing those resident weights for every row —
   mirroring tiny-cuda-nn's row-chunking rather than the naive "one giant
   threadgroup, one thread per sample" approach that already broke once in
   Phase 2.
2. Threadgroup-memory row stride is padded by an empirically-chosen constant
   to test whether Apple's threadgroup memory has an analogous
   bank-conflict sensitivity worth avoiding.
3. Per row: layer-1 matmul via SIMD-group cooperative dot products →
   activation (ReLU) → layer-2 matmul → write only the final output.
   Intermediate activations never leave threadgroup memory/registers.
4. Hash-encoding lookup and both MLP layers happen in a single kernel
   dispatch per batch — one read from device memory in, one write out.
5. Wide vector loads/stores and fp16 storage are tried as bandwidth
   optimizations on top of (1)-(4), each measured independently so it's
   clear which change (if any) actually earns its keep on this hardware.

## 7. Implementation Plan (phased, toy-first, YAGNI)

**Repository layout** (settled after all phases below were built — see the
cleanup note in the consolidated checklist):
```
src/          complete, shipped kernel implementations only (one file per phase)
tests/<phase>/    correctness checks: shared problem definition (common.py),
                  numpy reference, gen_data.py, test_<phase>.mojo + .py
benchmarks/<phase>/  CPU/MPS/Mojo performance comparisons, plus any
                     comparison variants that lost a decision gate
                     (e.g. benchmarks/mlp/'s naive/padded/fp32 variants)
scripts/      one-off utilities: checkpoint extraction, frame generation,
              PNG saving - not tests, not benchmarks, not shipped kernels
data/         generated/extracted fixture data (gitignored, regenerate via
              each tests/<phase>/gen_data.py or scripts/extract_checkpoint.py)
renders/      rendered PNG output (gitignored, regenerate via scripts/save_frames.py)
```

Each phase's implementation lives under `src/`, its correctness tests under
`tests/<phase>/`, and its performance comparisons under `benchmarks/<phase>/`
(none of this touches the sibling `nerf_render_pipeline` project's
`render.py`/`download.py`/`upload.py`). A phase is not started until the
previous phase's benchmark is recorded and reviewed.

### Phase 0 — Environment & Smoke Test — COMPLETE (2026-07-13)
- [x] Confirm macOS version ≥ 15 and Xcode ≥ 16 on the M1 machine
- [x] Install Mojo/MAX (nightly channel, per current Apple Silicon GPU support docs)
- [x] Record exact Mojo/MAX version, macOS version, chip variant (M1 base/Pro/Max) in this doc
- [x] Run official Mojo GPU Puzzle #1 (or equivalent smoke kernel) targeting `DeviceContext(api="metal")`
- [x] Confirm kernel launches and produces correct output vs. a trivial CPU check
- [x] Set up a `benchmarks/` convention: each toy example writes timing results to a common format (e.g. CSV or a results table appended to §9)

**Recorded environment:**
- macOS 15.6.1, Xcode 26.2 (both exceed minimums)
- Chip: Apple M1 base variant, 8 cores (4P+4E), 8-core GPU, **8 GB unified memory** (no headroom — close other apps during kernel compiles)
- Mojo `1.0.0b3.dev2026071206`, MAX `26.5.0.dev2026071206`, installed via `pixi` from the **`max-nightly`** conda channel (`https://conda.modular.com/max-nightly`), pinned `mojo = "<1.0.0"` — see `pixi.toml`
- **Important, non-obvious finding**: installing from the nominally-stable `max` channel (`mojo 1.0.0b2`) produced a broken environment — `from collections import List` / `from gpu.host import DeviceContext` failed with "unable to locate module", even though `modular.cfg`'s `import_path` pointed at the right directory. This was **not** a config/install bug — it turned out the standard library has been re-namespaced under a `std.` prefix (`std.gpu`, `std.memory`, `std.sys`, `std.testing`, etc.) rather than top-level (`gpu`, `sys`, `collections`). The old top-level import paths that appear in most existing docs/tutorials/training data no longer resolve. **All future Mojo code in this project must use `std.`-prefixed imports** — confirmed working: `from std.gpu.host import DeviceContext`, `from std.gpu import thread_idx`, `from std.memory import UnsafePointer`, `from std.testing import assert_equal`, `from std.sys import has_accelerator`.
- Verified via the official `modular/mojo-gpu-puzzles` repo (cloned temporarily to `/tmp`, not vendored into this repo): `pixi run check-macos` passed, `pixi run gpu-specs` correctly detected "Apple M1 GPU / 8 cores / Metal Support: Yes", and puzzle 1's solution ran correctly on the Metal backend.
- Our own smoke kernel at `tests/test_environment.mojo` (self-authored, not copied from Modular's proprietary puzzle solutions) launches a kernel via `DeviceContext(api="metal")`, runs `output[i] = a[i]*2 + i` across 16 threads, and asserts the result against expected values computed on the host — passes: `Phase 0 smoke kernel complete on Metal ✅`.

### Phase 1 — Toy: Ray Generation (parallel elementwise, sanity kernel) — COMPLETE (2026-07-13)
- [x] Define toy problem: N synthetic camera poses × H×W pixels → ray origin/direction (e.g. N=1, H=W=1024 → ~1M rays)
- [x] Baseline A: numpy CPU implementation, wall-clock timed (mean of ≥10 runs, warm cache)
- [x] Baseline B: PyTorch `torch.device("mps")` implementation, same timing protocol
- [x] Mojo/Metal kernel: one thread per ray, direct port of the matrix-vector math (no shared memory needed — this phase exists to validate the launch/indexing plumbing, not to test an optimization idea)
- [x] Correctness check: Mojo output matches numpy baseline within float tolerance (e.g. `max_abs_diff < 1e-4`)
- [x] Record timings + speedup ratio in §9
- [x] Decision: if the Mojo kernel is not at least correct and functioning, stop and debug tooling before Phase 2 — do not proceed on a broken foundation

**Result: Mojo kernel correct (max abs diff 8.4e-8 vs numpy) and fast — proceed to Phase 2.**
Implementation: `src/raygen.mojo` (complete kernel + internal timing), `tests/raygen/` (`common.py` — single source of truth for camera params and the numpy reference implementation; `test_raygen.mojo` + `test_raygen.py` — small 8×8 grid, dumps raw values, compared elementwise against numpy), `benchmarks/raygen/` (`bench_numpy.py` / `bench_torch_mps.py` — CPU/MPS baselines, timed with the same protocol (2 warmup + mean of 10); `bench_mojo.py` — runs `src/raygen.mojo`, which is timed internally (`std.time.perf_counter_ns`, 2 warmup + mean of 10 kernel-dispatch+sync calls) so the Mojo number is directly comparable to the in-process numpy/torch timings, no process-startup overhead included)

### Phase 2 — Toy: Multiresolution Hash Encoding Gather — COMPLETE (2026-07-13)
- [x] Define toy problem: small synthetic hash-grid (e.g. L=4 levels, table size 2^14, feature dim 2) + a batch of random 3D points (e.g. 1M points), output = concatenated interpolated features
- [x] Baseline A: numpy CPU gather + trilinear interpolation
- [x] Baseline B: PyTorch MPS equivalent (`torch.gather`/manual interpolation on `mps` device)
- [x] Mojo/Metal kernel: one thread (or small thread-group) per point, per-level gather of 8 corner values + trilinear interpolation, levels processed in a loop within the same kernel
- [x] Correctness check vs. numpy baseline
- [x] Record timings + speedup ratio in §9
- [x] Decision gate: if speedup here is not substantially better than Phase 1's (this stage's whole premise is a big win from parallel gather), investigate before continuing — this is expected to be the strongest signal in the whole plan

**Result: Mojo kernel correct (max abs diff 1.4e-9 vs numpy) and dramatically faster (252x vs numpy, vs 43x for Phase 1) — decision gate passed cleanly, proceed to Phase 3.**
Implementation: `src/hashenc.mojo` (complete kernel + internal timing, data read from `data/hashenc/`), `tests/hashenc/` (`common.py` — problem definition: 4 levels, resolutions [16,32,64,128] (geometric growth from base 16), table size 2^14, feature dim 2; level 0 is dense-indexed ((16+1)^3 <= table size), levels 1-3 use instant-ngp's spatial hash (xor of coordinate-prime products, wrapping uint32) — both code paths are exercised, matching the real algorithm's behavior on a real scene; `gen_data.py` — writes the (deterministic, fixed-seed) hash tables and query points to raw float32 `.bin` files under `data/hashenc/` so Mojo can load the *exact* same data as the numpy/PyTorch baselines (Mojo can't import a Python module) — this also previews the real Phase 5/6 need to load real data from disk; `test_hashenc.mojo` + `test_hashenc.py` — N=1000 points, dumps raw values, compared elementwise against numpy), `benchmarks/hashenc/` (`bench_numpy.py` / `bench_torch_mps.py` — CPU/MPS baselines; the MPS version emulates numpy's uint32 hash arithmetic with masked int64 ops since torch has no convenient uint32 support on MPS; `bench_mojo.py` — full N=1,000,000 points via `src/hashenc.mojo`, timed internally (same protocol as Phase 1))

**Non-obvious finding carried forward to later phases:** launching this kernel with a single threadgroup of 1000 threads (`grid_dim=1, block_dim=1000`) *silently* produced all-zero output with no error — the kernel's register footprint (4 levels x ~15 live variables each) apparently exceeded a Metal threadgroup limit that Mojo doesn't currently surface as a launch-time error. Switching to `grid_dim=10, block_dim=100` (same total thread count, smaller groups) fixed it immediately. **Lesson: on Apple GPU, prefer many small threadgroups over few large ones, and always sanity-check kernel output against a baseline rather than trusting "it compiled and ran without error."**

### Phase 3 — Toy: Tiny MLP Forward Pass (naive vs. fused) — the critical phase — COMPLETE (2026-07-13)
- [x] Define toy problem: 2-layer MLP (e.g. 32→64→64→4), batch of feature vectors sized to match Phase 2's output (e.g. 1M rows)
- [x] Baseline A: numpy/BLAS CPU GEMM (`@` operator, single dense matmul per layer)
- [x] Baseline B: PyTorch MPS GEMM
- [x] Mojo/Metal variant 1 (naive): separate kernel per layer, intermediate activations written to and read from device memory — simplest possible correct implementation
- [x] Mojo/Metal variant 2 (fused, per §6): weights loaded into threadgroup memory once per dispatch, reused across a **row-chunk of multiple batch rows processed by one small, fixed-size threadgroup** (not one thread per sample) — mirrors tiny-cuda-nn's `N_ITERS` row-chunking and directly avoids repeating Phase 2's register-limit silent-failure bug; both layers + activation computed per row without intermediate global-memory writes. **Deviation from the original plan, decided during implementation**: used per-thread-serial dot products against the resident shared weights rather than SIMD-group *cooperative* (cross-thread) dot products — the memory-residency win doesn't require cross-thread reduction, and per-thread-serial is simpler/lower-risk; see the probe finding below for why cooperative reduction was still worth confirming as available.
- [x] Probe Mojo's Metal-backend SIMD-group cooperative reduction/shuffle intrinsics (find the actual exposed names — do not assume they match CUDA's warp-shuffle API) before relying on them in variant 2 — **confirmed real and working**: `from std.gpu.primitives.warp import sum as warp_sum, WARP_SIZE` and `lane_id()` from `std.gpu` (found in `mojo-gpu-puzzles` solution `p24`). Not used in the Phase 3 kernel (see deviation above) but validated as available for a future optimization pass.
- [x] Empirically tune a threadgroup-memory row-padding constant (Metal-appropriate analog of tiny-cuda-nn's `SKEW`, found in `/tmp/tiny-cuda-nn/src/fully_fused_mlp.cu`) and measure whether padding the shared-memory row stride changes throughput on Apple's (undocumented) threadgroup-memory bank geometry — don't assume the CUDA constant (`8`) applies. **Result: no measurable difference** (107.8ms unpadded vs 109-116ms padded, within run-to-run noise). Likely explanation: this kernel's threads all read the *same* shared weight address at the same point in lockstep (a broadcast access pattern), not the divergent per-thread-column access pattern tiny-cuda-nn's tile-based `wmma` loads have — so there was nothing for padding to fix here. A real, useful negative result, not a failed experiment.
- [x] Probe whether Mojo's Metal backend exposes a wide/vector load-store primitive (e.g. via `LayoutTensor` or a SIMD vector type) and, if so, use it for weight/activation staging instead of the scalar element-by-element copy loops used in Phase 1/2 (tiny-cuda-nn moves data via 128-bit `int4` loads, not scalar loops) — **confirmed real**: `aligned_load[width=N]` / `store[width=N]` on `LayoutTensor`-like objects (found in `mojo-gpu-puzzles` solutions `p23`/`p35`). Not adopted in Phase 3's kernels (would require porting from raw `UnsafePointer` to the `TileTensor`/`LayoutTensor` API — a larger refactor than this phase's hypothesis test needed) — flagged as a concrete, validated follow-up optimization for Phase 5 integration if host-staging bandwidth turns out to matter at that point.
- [x] Try `Float16` storage for weights/activations as a separate, independently-measured variant — a pure bandwidth/register-pressure trick, decoupled from the tensor-core question (no dedicated matrix hardware on M1–M4 either way, see §4). **Result: real win** — 59.9ms vs the fp32 fused variant's 107.8ms (1.8x faster), correctness within 6.8e-4 of the numpy baseline (fp32 accumulation kept error much lower than naive fp16-everywhere would have).
- [x] Correctness check: both Mojo variants match numpy baseline within tolerance
- [x] Record timings for all four (CPU, MPS, Mojo-naive, Mojo-fused) in §9
- [x] **Explicit decision gate**: does Mojo-fused meaningfully beat Mojo-naive?
  - **Yes, clearly** — fp32 fused (107.8ms) beats fp32 naive (284.9ms) by 2.64x; fp16 fused (59.9ms) beats naive by 4.76x. The redesign concept (§6) is validated: keeping weights resident in threadgroup memory and reusing them across a row-chunk, instead of round-tripping every layer's activations through global memory, is a real and large win on Apple Silicon even without tensor cores. → proceed to Phase 4/5, carry the fused+fp16 design forward as the real MLP kernel design.
  - Note: this mirrors tiny-cuda-nn's own strategy of fusing only where it measurably helps (falling back to a separate matmul for output widths > 16) rather than forcing one fused kernel to cover every case
  - **Also notable**: naive Mojo (284.9ms) was *not* faster than PyTorch MPS (202.0ms) on this stage — confirming the Open Risks note (§11) that a naive hand-written Mojo kernel doesn't automatically beat a mature framework's GPU backend. It took the fused redesign to beat MPS (107.8ms fp32 / 59.9ms fp16 vs 202.0ms MPS).

**Follow-up: was the weight-residency win actually maximized, or just lucky?** `ROWS_PER_THREAD=10` (how many batch rows each thread processes before its threadgroup's one-time weight load is "paid off") was picked arbitrarily in the design above, just because it divided the batch evenly. Since this amortization ratio is the whole mechanism behind the redesign, it was swept explicitly (`benchmarks/mlp/sweep_rows_per_thread.py`, `THREADS_PER_GROUP=100` fixed) to check for headroom:

| ROWS_PER_THREAD | rows/threadgroup | mean time |
|---|---|---|
| 5 | 500 | 107.4 ms |
| **10 (original pick)** | **1000** | **107.1 ms — best** |
| 20 | 2000 | 107.7 ms |
| 50 | 5000 | 109.4 ms |
| 100 | 10000 | 114.7 ms |
| 200 | 20000 | 129.6 ms |
| 500 | 50000 | 157.3 ms |
| 1000 | 100000 | 170.3 ms |

**Result: there was no headroom left — the arbitrary original choice happened to already sit in the flat optimum, and pushing amortization further actively hurts.** Weight-load cost is already negligible relative to compute once each threadgroup handles just 5-20 rows; past that, performance gets steadily *worse*, because a higher `ROWS_PER_THREAD` shrinks the total number of threadgroups dispatched (2000 groups at rpt=5 vs. just 10 groups at rpt=1000) — with only 8 GPU cores on the M1, too few threadgroups starves the GPU of parallel work to hide latency with, and that occupancy loss outweighs the reuse benefit. This is the same tradeoff tiny-cuda-nn's `N_ITERS = 8 vs 2` constant encodes for CUDA (§6) — the sweep independently rediscovered the same ceiling empirically on Metal, with a different optimal number, exactly as §2's principle expects (extract the *technique*, tune the *constant* for the actual hardware).

**Result summary**: Implementation: `src/mlp.mojo` (the fused+fp16 winner, complete kernel + internal timing, data read from `data/mlp/`), `tests/mlp/` (`common.py` / `gen_data.py` — 32→64→64→4 MLP (ReLU hidden layers, linear output), N=1,000,000 rows, weights + input written to both fp32 and fp16 binary files under `data/mlp/`; `test_mlp.mojo` + `test_mlp.py` — correctness check for the shipped fused+fp16 implementation, N=1000 rows), `benchmarks/mlp/` (`bench_numpy.py` / `bench_torch_mps.py` — CPU/MPS baselines; `mlp_naive.mojo` — 3 separate kernel dispatches, intermediate activations round-tripped through device memory; `mlp_fused_fp32.mojo` — weights cooperatively loaded into threadgroup memory once per group (100 threads/group, 10 rows/thread = 1000 rows/group), reused for every row, no intermediate global writes; `mlp_fused_fp32_padded.mojo` — SKEW-analog padding experiment (see above); `bench_mojo.py` — parameterized runner for any of the above (defaults to `src/mlp.mojo`); `sweep_rows_per_thread.py` — the amortization-ratio sweep above). The three comparison variants (naive/fp32/fp32-padded) are kept in `benchmarks/` rather than `src/` since they lost the decision gate below — `src/` holds only the shipped implementation, per this project's own YAGNI principle.

### Phase 4 — Toy: Volume Compositing (parallel-across-rays, sequential-within-ray) — COMPLETE (2026-07-13)
- [x] Define toy problem: synthetic per-sample (sigma, rgb) values, e.g. 128 samples × 100k rays, alpha-composite along each ray with early termination (transmittance < epsilon)
- [x] Baseline A: numpy vectorized (cumprod-based transmittance, no early-exit optimization since it doesn't vectorize cleanly)
- [x] Baseline B: PyTorch MPS equivalent
- [x] Mojo/Metal kernel: one thread (or SIMD-group) per ray, sequential loop over that ray's samples with early-exit branch
- [x] Apply the threadgroup-sizing lesson from Phase 2/3 (prefer many small, fixed-size threadgroups over one large one; keep per-thread register footprint modest) when choosing `grid_dim`/`block_dim` here, rather than rediscovering the same silent-failure mode — used 100 threads/group (the same value proven safe in Phase 2/3), 1000 groups
- [x] Correctness check vs. numpy baseline
- [x] Record timings + speedup ratio in §9

**Result: Mojo kernel correct (max abs diff 1.1e-6 vs numpy, despite early termination discarding negligible-weight tail samples) and fast — 41.0x vs numpy, 6.5x vs PyTorch MPS.**
Implementation: `src/composite.mojo` (complete kernel + internal timing, data read from `data/composite/`), `tests/composite/` (`common.py` / `gen_data.py` — 100,000 rays × 128 samples, fixed per-sample step size, standard NeRF alpha-compositing equations; numpy reference does the full cumprod-based transmittance with no early exit (doesn't vectorize cleanly across the batch dimension); `test_composite.mojo` + `test_composite.py` — N=1000 rays, dumps raw RGB values, compared elementwise against numpy), `benchmarks/composite/` (`bench_numpy.py` / `bench_torch_mps.py` — CPU/MPS baselines, both using the same non-early-exit vectorized algorithm (an apples-to-apples "framework GPU baseline", not the optimization Mojo is testing); `bench_mojo.py` — full N=100,000 rays via `src/composite.mojo`, timed internally (same protocol as Phases 1-3))

This is the one stage where the Mojo speedup comes from an *algorithmic* advantage (per-thread early termination, which a batched vectorized CPU/MPS implementation structurally can't do) rather than a memory-hierarchy trick — a different kind of win than Phases 2/3, and worth noting as such rather than attributing it to "GPU parallelism" generically.

### Decision Gate Before Phase 5 — REVIEWED (2026-07-13) — GO, with caveats
- [x] Review all four toy benchmark tables in §9 together
- [x] Confirm overall projected pipeline speedup (product/composition of stage speedups, weighted by where real render time is actually spent) is worth the added local-tooling complexity vs. just using the existing Modal/A100 render path
- [x] Only proceed to Phase 5 if this is a clear yes — this is the primary YAGNI checkpoint for the whole project

**The per-stage speedup numbers (42.7x, 251.6x, 2.67x-4.82x, 41.0x) are not
directly comparable on their own — they don't run the same number of times
per frame.** Ray gen and compositing run once per *ray*; hash encoding and
the MLP run once per *sample along the ray* (e.g. 128x more calls at 128
samples/ray). Weighting by where a real frame actually spends time, at a
representative 800×800 resolution (640,000 rays) × 128 samples/ray
(81.92M points, no occupancy-grid skipping — excluded from v1, see §2) and
linearly extrapolating each phase's measured per-unit time:

| Stage | numpy (CPU), extrapolated | PyTorch MPS, extrapolated | Mojo (best variant), extrapolated |
|---|---|---|---|
| Ray gen (640k rays) | 18.6 ms | 8.9 ms | 0.4 ms |
| Hash encoding (81.92M points) | 61.77 s | 21.00 s | 0.246 s |
| MLP forward (81.92M rows, fused fp16) | 23.61 s | 16.55 s | 4.90 s |
| Compositing (640k rays) | 1.65 s | 0.26 s | 0.040 s |
| **Total per frame** | **~87.05 s** | **~37.83 s** | **~5.19 s** |

**Mojo end-to-end: ~16.8x faster than CPU-only, ~7.3x faster than an
all-PyTorch-MPS pipeline.** Both are real, worthwhile wins — but two
caveats need to be stated plainly rather than buried under the headline
per-stage numbers:

1. **The MLP forward pass dominates total frame time in every
   implementation** (94ms of the CPU total's 87s comes from ray gen +
   compositing combined; the MLP alone is ~4.9s out of Mojo's ~5.2s
   total) — because it runs once per *sample*, not once per *ray*, and
   because it's the one stage with no dedicated matrix hardware to
   exploit on M1 (§4). The stage with the flashiest individual speedup
   (hash encoding, 252x) is not the stage that determines whether a frame
   feels fast.
2. **~5.2 seconds/frame is not real-time** — it's an offline/batch render
   rate, consistent with this project's stated goal (§1: "local, offline
   ... renderer", not a live viewer) but a real expectation to set before
   Phase 5. Real instant-ngp's real-time performance leans heavily on
   occupancy-grid empty-space skipping (typically cutting effective
   samples/ray far below 128) and tensor-core-accelerated fused MLPs —
   both explicitly out of scope for v1 (§2). If real-time interactivity
   ever becomes a goal, occupancy-grid skipping is the next lever to pull
   (it reduces the MLP/hash-encoding stages' sample counts directly,
   which is where nearly all the time is going) — not further micro-tuning
   the kernels already built.

**Decision: GO.** The speedup is real and substantial even with those
caveats — proceed to Phase 5, carrying forward the fused+fp16 MLP kernel,
the Phase 2 hash-encoding kernel, and the Phase 1/4 kernels as-is.

### Phase 5 — Toy: Occupancy-Grid-Gated Ray Marching — COMPLETE (2026-07-13)

Added after the Decision Gate passed (§7 old text called this "occupancy-grid
empty-space skipping... not in scope here" — that scope note applied to v1
before the gate passed; extending was always intended once it did). Kept to
the same toy-first rigor as Phases 1-4.

**How this phase got real data without spending more Modal money**: rather
than the originally-planned `ns-export`, the actual trained checkpoint
(`step-000029999.ckpt`, a full 30k-iteration run) turned out to already
exist in the `nerf-data` Modal volume from prior training — `modal volume
get` downloads it directly (data egress only, no GPU time). See
`scripts/extract_checkpoint.py`, which writes into `data/occupancy/`.

**What's real and what's a placeholder, and why (important — read before
Phase 6 too):** the checkpoint's occupancy grid (`_model.occupancy_grid.*`
— 4 cascaded AABB levels x 128^3 binary occupancy) and the real camera
poses/intrinsics (`transforms.json`, standard nerfstudio/COLMAP format) are
plain, unambiguous tensors/JSON — directly usable, no guessing involved.
The hash-grid + MLP weights (`_model.field.mlp_base.model.params`, one flat
12.2M-float tensor) are a different story: NVIDIA's tinycudann library
packs the hash tables for all 4 levels *and* the fused MLP's weight
matrices into that single tensor using a layout defined only in tcnn's CUDA
source (padding/interleaving tuned for its own tensor-core kernel) — not
safely reverse-engineerable from the Python side in reasonable time, and
tinycudann itself can't be installed here to check (compiled CUDA
extension, needs NVIDIA hardware). Getting this wrong would silently
produce wrong colors, not a crash — exactly the failure mode this whole
project has tried to avoid (see the Phase 2 threadgroup-size bug). So this
phase (and Phase 6) use a cheap synthetic placeholder function of position
standing in for "whatever the real network would have computed" — enough
to exercise and measure the real thing being tested (how much compute
empty-space skipping avoids), while being explicit that the actual
rendered colors are not the trained scene's real appearance.

- [x] Define toy problem: real 4-level cascaded occupancy grid + real single-camera ray field (400x300 downscaled from the real 8064x6048 intrinsics, aspect-ratio-preserved), march up to 1024 candidate samples/ray, skip (not mask) unoccupied ones entirely
- [x] Baseline A: numpy, vectorized occupancy check + masking (can't skip compute for a batch)
- [x] Baseline B: PyTorch MPS equivalent, same algorithm
- [x] Mojo/Metal kernel: one thread per ray, sequential march with real skip of unoccupied candidates + early transmittance termination
- [x] Correctness check vs. numpy baseline
- [x] Record timings + speedup ratio, and the fraction of candidates actually evaluated, in §9

**Result: correct (8.3e-7 vs numpy) and fast (21.0x vs numpy, 26.8x vs PyTorch MPS) — and only ~6.6% of the 1024 candidate samples/ray were actually evaluated**, which is the real number that matters: on a real scene, that's a ~15x reduction in how many times the (in reality expensive, Phase 2+3) hash-encoding+MLP network needs to run per ray, not just a GPU-vs-CPU speedup.

**Notable, somewhat surprising result**: PyTorch MPS (8.69s) was *slower* than plain numpy CPU (6.80s) on this stage — the 1024-step Python loop dispatches 1024 small MPS kernel launches per run, and per-launch overhead dominates for a batch this size. A concrete example of the Open Risks note (§11): a GPU framework isn't automatically faster, especially for many small sequential dispatches.

Implementation: `src/occupancy.mojo` (complete kernel + internal timing, data read from `data/occupancy/`), `scripts/extract_checkpoint.py` (pulls the real data out of the checkpoint), `tests/occupancy/` (`common.py` — real-data loaders + numpy reference, `gen_data.py`, `test_occupancy.mojo` + `test_occupancy.py`), `benchmarks/occupancy/` (`bench_numpy.py` / `bench_torch_mps.py`, `bench_mojo.py` — runs `src/occupancy.mojo`).

### Phase 6 — Real Pipeline Integration (adapted scope — see Phase 5's data-availability notes)

The original Phase 5 plan (export weights, wire Phase 1-4 together, PSNR
against `ns-render`) is adapted given the tinycudann packing problem above:
this phase wires real poses + the real occupancy grid into one multi-frame
render, but cannot do the PSNR-vs-`ns-render` comparison (there's nothing
correctly-colored yet to compare against) and doesn't need a separate CPU
fallback benchmark (Phase 5 already measured that comparison per-algorithm).

- [x] Load real camera poses for **every** real frame (not just one) from `transforms.json`, reprojected into the occupancy grid's normalized scene-box space via `dataparser_transforms.json`'s similarity transform
- [x] Wire ray generation + occupancy-grid-gated marching + compositing into one per-frame render pass (this is exactly Phase 5's kernel — each ray is independent regardless of which frame it belongs to, so "multi-frame" here is just a bigger batch, not new logic)
- [x] Render all 17 real camera frames, save as PNGs for visual inspection
- [x] Benchmark end-to-end per-frame time
- [x] ~~Compare visually/numerically (PSNR) against `ns-render`~~ — **not possible**: the rendered colors use the Phase 5 placeholder sigma/rgb, not the real trained network, so a PSNR number would be meaningless (comparing placeholder noise-shaped-like-the-real-object against the real photo). What *is* validated instead: the images are structured and 3D-coherent (different real camera poses produce different but geometrically plausible content, following the real occupancy grid's shape), not visual noise — see the PNGs in `renders/`.
- [x] Record results in §9

**Result: 13.06s for all 17 real frames (768ms/frame average) in a single dispatch.** Implementation: `src/pipeline.mojo` (same march kernel as Phase 5, bigger batch — data read from `data/pipeline/` and `data/occupancy/`), `scripts/frames.py` (multi-frame ray generation, reusing Phase 5's loaders), `scripts/generate_frame_rays.py`, `scripts/save_frames.py` (splits the flat output into per-frame PNGs under `renders/`), `benchmarks/pipeline/bench_mojo.py`.

**What would need to happen for a real, colorimetrically-accurate render**: either (a) get access to an NVIDIA GPU to install tinycudann and use its own Python bindings to correctly split `mlp_base.model.params` into hash tables + MLP weights (the only fully safe way to get the exact layout), or (b) reverse-engineer tcnn's grid encoding + fully-fused-MLP packing order from its CUDA source (`tiny-cuda-nn/include/tiny-cuda-nn/encodings/grid.h` and `networks/fully_fused_mlp.h`) closely enough to reproduce byte-for-byte, which is a real, scoped, but nontrivial follow-up task — not attempted here given the risk of silently-wrong output outweighing the benefit for a project whose actual goal (per §1) is proving out the Mojo/Metal kernels, not reproducing this specific scene photorealistically.

## 8. Benchmark Methodology

- Every benchmark reports: device/framework, problem size, mean wall-clock
  time over ≥10 runs after 1–2 warmup runs (GPU kernels have first-call
  compilation overhead that must not be counted), and speedup relative to the
  numpy CPU baseline for that toy example.
- Correctness is checked before performance: a GPU implementation that is
  fast but wrong doesn't get a speedup number, it gets a bug report.
- Raw timing output is appended to `benchmarks/results.csv` (via
  `benchmarks/record.py`), results summarized into the tables in §9. See §7's
  per-phase notes for where each phase's implementation/tests/benchmarks
  live (`src/`, `tests/<phase>/`, `benchmarks/<phase>/` respectively).

## 9. Benchmark Results (fill in as phases complete)

### Phase 1 — Ray Generation
| Implementation | Problem size | Mean time | Speedup vs CPU |
|---|---|---|---|
| numpy (CPU) | N=1,048,576 rays (1024x1024) | 30.391 ms | 1.0x |
| PyTorch (MPS) | N=1,048,576 rays (1024x1024) | 13.956 ms | 2.18x |
| Mojo (Metal) | N=1,048,576 rays (1024x1024) | 0.712 ms | 42.7x |

Correctness: Mojo max abs diff vs numpy = 8.4e-8 (8x8 grid check); PyTorch MPS max abs diff vs numpy = 1.8e-7. Both well under the 1e-4 tolerance.

### Phase 2 — Hash Encoding Gather
| Implementation | Problem size | Mean time | Speedup vs CPU |
|---|---|---|---|
| numpy (CPU) | N=1,000,000 points, 4 levels, table=16384, F=2 | 754.028 ms | 1.0x |
| PyTorch (MPS) | N=1,000,000 points, 4 levels, table=16384, F=2 | 256.399 ms | 2.94x |
| Mojo (Metal) | N=1,000,000 points, 4 levels, table=16384, F=2 | 2.997 ms | 251.6x |

Correctness: Mojo max abs diff vs numpy = 1.4e-9 (N=1000 check); PyTorch MPS max abs diff vs numpy = 1.9e-9. Both well under the 1e-4 tolerance.

### Phase 3 — Tiny MLP Forward
| Implementation | Problem size | Mean time | Speedup vs CPU |
|---|---|---|---|
| numpy/BLAS (CPU) | N=1,000,000 rows, 32→64→64→4 | 288.261 ms | 1.0x |
| PyTorch (MPS) | N=1,000,000 rows, 32→64→64→4 | 202.047 ms | 1.43x |
| Mojo naive (Metal) | N=1,000,000 rows, 32→64→64→4 | 284.896 ms | 1.01x |
| Mojo fused, fp32 (Metal) | N=1,000,000 rows, 32→64→64→4 | 107.819 ms | 2.67x |
| Mojo fused, fp32 + SKEW-analog padding (Metal) | N=1,000,000 rows, 32→64→64→4 | ~109-116 ms | ~2.5x (no improvement over unpadded — see notes above) |
| Mojo fused, Float16 (Metal) | N=1,000,000 rows, 32→64→64→4 | 59.859 ms | 4.82x |

Correctness: all Mojo fp32 variants (naive, fused, fused+padded) match numpy to 5.2e-8 (N=1000 check); the Float16 variant matches to 6.8e-4 (looser tolerance expected, fp32 accumulation kept it well within a 5e-2 bound). PyTorch MPS max abs diff vs numpy = 6.0e-7.

Naive Mojo was essentially tied with numpy CPU and slower than PyTorch MPS — the whole speedup came from the fused redesign (weight residency in threadgroup memory), not from "Mojo on GPU" alone. Fused fp16 was the fastest variant tested and the one carried forward.

### Phase 4 — Volume Compositing
| Implementation | Problem size | Mean time | Speedup vs CPU |
|---|---|---|---|
| numpy (CPU) | N=100,000 rays x 128 samples | 258.302 ms | 1.0x |
| PyTorch (MPS) | N=100,000 rays x 128 samples | 40.920 ms | 6.31x |
| Mojo (Metal) | N=100,000 rays x 128 samples | 6.300 ms | 41.0x |

Correctness: Mojo max abs diff vs numpy = 1.1e-6 (N=1000 check, despite early termination vs numpy's full-sum reference); PyTorch MPS max abs diff vs numpy = 6.0e-7. Both well under the 1e-4 tolerance.

### Phase 5 — Occupancy-Grid-Gated Ray Marching
| Implementation | Problem size | Mean time | Speedup vs CPU |
|---|---|---|---|
| numpy (CPU) | N=49,152 rays x 1024 candidate samples (real occupancy grid + real camera) | 6804.4 ms | 1.0x |
| PyTorch (MPS) | N=49,152 rays x 1024 candidate samples (real occupancy grid + real camera) | 8685.7 ms | 0.78x (slower than CPU) |
| Mojo (Metal) | N=49,152 rays x 1024 candidate samples (real occupancy grid + real camera) | 322.5 ms | 21.1x |

Correctness: Mojo max abs diff vs numpy = 8.3e-7 (N=128 check); PyTorch MPS max abs diff vs numpy = 1.8e-7. Mean fraction of candidate samples actually evaluated (Mojo): 6.58% — a ~15x reduction in how often the per-sample network would need to run on a real scene.

### Phase 6 — Real Pipeline Integration
| Implementation | Frame resolution | Mean time/frame | Notes |
|---|---|---|---|
| Mojo (Metal), local, 17 real frames | 400x300, real poses + real occupancy grid | 768.2 ms | 13.06s total for all 17 frames in one dispatch; no CPU/MPS baseline (integration test, not a new algorithm — see Phase 5 for the per-algorithm comparison); PSNR-vs-`ns-render` not possible, see Phase 6 notes in §7 |

## 10. Consolidated Checklist

- [x] Phase 0 complete (environment verified, smoke test passes)
- [x] Phase 1 complete (ray gen: correct + benchmarked)
- [x] Phase 2 complete (hash encoding: correct + benchmarked)
- [x] Phase 3 complete (MLP naive + fused: correct + benchmarked, fusion decision made)
- [x] Phase 4 complete (compositing: correct + benchmarked)
- [x] Decision gate reviewed and passed
- [x] Phase 5 complete (occupancy-grid-gated marching: correct + benchmarked, real data)
- [x] Phase 6 complete (real poses + real occupancy grid wired into a multi-frame render; PSNR comparison not possible, see notes)

## 11. Open Risks / Unknowns

- Mojo's Apple GPU backend is young; API surface may change between nightlies during the course of this project — pin a specific version at Phase 0 and note breaking changes if upgrading.
- No dedicated matrix hardware on M1 means the MLP stage may simply not speed up as much as the other stages, regardless of kernel design — Phase 3's decision gate exists specifically to catch this early rather than assuming it away.
- Unified memory bandwidth on base M1 is shared between CPU and GPU and is lower than higher M1 Pro/Max/Ultra variants or a discrete cloud GPU — absolute numbers will vary by exact chip; record the chip variant in Phase 0.
- If PyTorch MPS baselines turn out faster than a naive Mojo kernel on some stage, that's a valid outcome — it means "just use PyTorch/MPS for that stage" rather than hand-written Mojo, and the plan should say so rather than forcing a Mojo implementation everywhere.

## 12. References

- `NVlabs/tiny-cuda-nn` (actual source read for §6, not just described from
  memory): https://github.com/NVlabs/tiny-cuda-nn — specifically
  `src/fully_fused_mlp.cu` and `include/tiny-cuda-nn/networks/fully_fused_mlp.h`

- Apple Silicon GPU support in Mojo — Modular Forum: https://forum.modular.com/t/apple-silicon-gpu-support-in-mojo/2295
- MAX models can now run on Apple silicon GPUs — Modular Forum: https://forum.modular.com/t/max-models-can-now-run-on-apple-silicon-gpus/3283
- Modular 25.6: Unifying the latest GPUs from NVIDIA, AMD, and Apple: https://www.modular.com/blog/modular-25-6-unifying-the-latest-gpus-from-nvidia-amd-and-apple
- Apple Silicon GPU support · modular/modular · Discussion #3309: https://github.com/modular/modular/discussions/3309
- Mojo GPU Puzzles: https://puzzles.modular.com/
- Tiled Version — Mojo GPU Puzzles (#16): https://puzzles.modular.com/puzzle_16/tiled.html
- Memory-Efficient Tiled Processing — Mojo GPU Puzzles (#23): https://puzzles.modular.com/puzzle_23/tile.html
- Rigel: Reverse-Engineering the Metal 4.1 Tensor Compute Path on the Apple M4 Max GPU: https://arxiv.org/html/2606.12765v1
- Metal Performance Primitives (MPP) Programming Guide: https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf
- Mojo `gpu` module docs: https://docs.modular.com/mojo/std/gpu/
- Optimize custom ops for GPUs with Mojo (matmul tutorial): https://docs.modular.com/max/develop/custom-ops-matmul/
- modular/modular GitHub repo: https://github.com/modular/modular
