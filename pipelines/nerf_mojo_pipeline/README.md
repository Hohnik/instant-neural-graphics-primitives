# nerf-mojo-pipeline

Local, offline instant-ngp-style renderer built on Mojo/Metal, running on
Apple Silicon GPUs instead of a rented NVIDIA cloud GPU. Companion project
to `nerf_render_pipeline` (which trains the original model on Modal); this
repo trains its own small instant-ngp-style model and replaces the render
step, as a research/learning project on what translates from CUDA to Metal
and what doesn't.

## Setup

```sh
pixi install
```

Requires macOS 15+, Xcode 16+, and Apple Silicon.

## Repository layout

| Directory | Contents |
|---|---|
| `src/own_nerf.mojo` | The renderer: one fused Metal kernel that ray-marches our trained instant-ngp-style model (hash encoding + MLPs + compositing, gated by the baked occupancy grid). |
| `training/` | Our own from-scratch instant-ngp-style trainer (PyTorch/MPS, no tcnn/CUDA): `model.py`, `cameras.py`, `dataset.py`, `train.py`, `export_weights.py` (also bakes the occupancy grid), `profile_train.py` (component timings), `eval_reference.py`/`render_check.py`/`test_eval.mojo` (verify the Mojo port matches the trained model). |
| `scripts/` | The turntable-video pipeline for `own_nerf.mojo`: `generate_flythrough_rays.py` (interpolates a smooth camera path along the real poses), `save_flythrough_frames.py` (flat kernel output → upright PNGs), `encode_video.py` (PNGs → looping mp4), plus `extract_checkpoint.py` (one-time extraction of the real COLMAP camera poses, still the source of that data). |
| `data/` | Extracted poses, photos, trained weights (gitignored — regenerate via the scripts above). |
| `renders/` | Rendered PNG frames + `flythrough.mp4` (gitignored — regenerate via `just render-video`). |

## Running things

```sh
# train our own model on the real photos (also exports the Mojo weights +
# occupancy grid), then render the turntable flythrough (renders/flythrough.mp4)
just train
just render-video

# where does a training iteration spend its time?
just profile
```

## The scene box must contain the object

The historic "different 3D environments between views" fog artifact was
root-caused to the scene AABB, not the Mojo port or the camera path:
nerfstudio's pose normalization centers the CAMERA cloud at the origin,
and this capture looks down at the figurine from ~2 units above — so the
object sits at (0.04, −0.06, −1.93), outside the old origin-centered
[-1.5, 1.5]³ box. The model could not place geometry where the object
actually is and instead painted per-view billboards inside the box (sharp
at training poses, nebula anywhere else). The box in
`training/dataset.py` is now centered on the object (the least-squares
intersection of all 17 optical axes), which makes in-between views render
a view-consistent figurine. Interpolated poses are still softer than
captured ones — 17 photos with azimuth gaps up to 44° bound how sharp
novel views can be.

## Training performance on M1

`just profile` breaks a training iteration down by component. The paper's
seconds-scale training rests on two things the M1 base cannot fully match:
tensor cores (no Apple equivalent before the M5's Neural Accelerators)
and fully-fused CUDA train-step kernels. The M1 substitutes we use, each
validated by the profiler:

- **torch.compile's Metal backend** on the per-level hash encoding
  (fwd 125→21 ms) and the SH basis (5.9→0.3 ms) — inductor fuses the
  eager op chains that otherwise round-trip every intermediate tensor
  through DRAM. Compiled per level, not whole-model: one fused
  16-level kernel exceeds Metal's per-kernel buffer limit, and
  inductor's generated Metal *matmuls* are ~2x slower than MPS's
  hand-tuned ones, so the `nn.Linear` layers stay eager.
- **int32 hash arithmetic** (bit-identical to the uint32 hash) — M1 GPUs
  have no native int64, so the int64 coordinate hash was 2.3x slower
  than int32.

## Hand-fused Metal kernels (tcnn-style, all planned steps DONE)

All four planned optimizations are implemented; the hand-written kernels
live in `training/metal_encoding.py` and `training/metal_head.py`,
launched via `torch.mps.compile_shader` directly on MPS tensors
(zero-copy on unified memory - this beat the originally planned
torch<->Mojo/MLX bridge, which would have added an interop layer for no
gain). `just profile` (196k points, eager vs fused):

| component                    | eager    | fused    |
|------------------------------|----------|----------|
| full training iteration      | 329 ms   | 101 ms   |
| network fwd (enc+MLPs+SH)    | 151 ms   | 16 ms    |
| of which hash encoding       | 125 ms   | 6 ms     |
| render fwd+bwd (photo+dist)  | 293 ms   | 94 ms    |

1. **Fused hash-encoding kernel pair** (`metal_encoding.py`): forward
   matches eager to 2e-11; the hand-derived backward scatter-adds the 8
   trilinear corner gradients into the tables with native float atomics
   (fwd+bwd 21+65 ms -> 23 ms together).
2. **Fused MLP head** (`metal_head.py`): SH basis + both MLPs +
   trunc-exp + sigmoid, forward and backward (67 -> 48 ms fwd+bwd). One
   kernel PER LAYER with bias/activation fused into the epilogue - a
   whole-head mega-kernel was measured SLOWER than eager (~230 floats of
   per-thread activations spill out of registers; tcnn avoids that with
   tensor-core warp tiles M1 doesn't have). Weight grads are plain
   `torch.mm` over saved activations. All grads match eager to ~1e-6.
3. **Occupancy-gated sampling** (train.py): skips model evaluation at
   points in cells a density-EMA grid marks empty. Three empirical
   guards it needed: gate only below 50% occupancy (fog-phase training
   is faster ungated), EMA decay matched to the rebake cadence (0.95
   per 16 iters -> 0.45 per 250, else the grid never goes sparse), and
   compacted sizes bucketed to 16k (else MPS allocator fragmentation
   degrades iterations 84 -> 170+ ms over time). ~85 ms/iter once active.
4. **Renderer**: dropped the WARMUP/TIMED_RUNS benchmark passes in
   `own_nerf.mojo` - single launch, ~4x on `just render-video`'s Mojo step.

Net effect: 330 -> ~98 ms mean per iteration (3.3x); a full 3000-iter
`just train` takes **~4.5 min** (was 19). Remaining wall:
compositing/losses (~15 ms of eager elementwise ops), the dW matmuls,
and the optimizer - the next big step would be simdgroup-cooperative
GEMM tiles for the head, at heavily diminishing returns.

## Quality (PSNR) work

Two scenes now: `just train` (the real 17-photo capture) and
`python3 training/train.py 3000 --scene lego` (the original NeRF
authors' 106-view synthetic lego at 100x100,
`data/synthetic/tiny_nerf_data.npz` from bmild.github.io/nerf - exact
poses, no COLMAP error, no room backdrop; 6 views held out because
training PSNR on a many-view scene mostly measures memorization).

PSNR-limiting settings that were NOT necessary (all fixed, same 3000
iters, no extra training time):

- **Adam eps 1e-8 -> 1e-15, beta2 0.999 -> 0.99** (instant-ngp's
  values): hash-table entries get tiny sparse gradients; the default eps
  caps their effective step size. The single biggest quality lever found.
- **MLP learning rate**: the old /10 handicap vs. the encoding was never
  measured; instant-ngp uses one LR for everything. Removed.
- **No LR decay**: added exponential decay to 0.1x over the run (large
  early steps place geometry, small late steps resolve detail).
- **Jittered sampling at eval**: stratified jitter is needed for
  TRAINING; at render time it is pure noise. Deterministic midpoint
  sampling + 192 samples at eval = +0.6 dB for free.
- (lego only) tiny_nerf's images are composited on BLACK - assuming
  white cost ~11 dB, the model faked the background as gray fog.

Results, 3000 iters each:

| scene              | before   | after    | train time |
|--------------------|----------|----------|------------|
| real (train PSNR)  | 22.2     | **25.9** | 4.3 min    |
| lego (HELD-OUT)    | -        | **28.9** | 3.3 min    |

Baseline context for lego: the original authors' tiny-NeRF notebook
(bmild/nerf `tiny_nerf.ipynb` - simplified NeRF, no view dependence, no
hierarchical sampling) trains 1000 iters at ~0.03 s/iter on a Colab GPU
(~1 min) and lands in the mid-20s PSNR on its held-out view; the full
NeRF paper's 32.5 dB lego number is a different regime entirely
(800x800 images, 100k+ iterations, ~4 h on a 2080 Ti in the PyTorch
port). We beat the like-for-like baseline on a laptop.

Hierarchical importance sampling (original NeRF's coarse-to-fine PDF
resampling) is implemented (`train.py sample_pdf`, per-scene
`n_importance`) and is a tale of two datasets:

- lego 100x100: OFF. It drives train PSNR 28.9 -> 33.1 while held-out
  DROPS to 28.25 at 2.3x the time - the extra surface detail it
  resolves is pure memorization at that image resolution.
- real capture at 480x360 (`just train-hd`): ON, and the current best
  model. The training photos are 2016x1512, so the old 200x150 training
  resolution was discarding ~10x of the available signal; at 480x360
  the detail the sampler resolves is real. 3000 iters in 9.5 min
  (~190 ms/iter incl. the gradient-free coarse pass), training PSNR
  25.2 on 5.8x more (and finer, i.e. strictly harder) pixels than the
  200x150 run's 25.9 - renders are visibly sharper on-pose AND
  off-pose (surface texture and coin detail resolved that the low-res
  model blurs away). A 1-minute probe (400 iters) is NOT enough to
  beat the converged low-res model - the resolution win needs the
  full run.

(Side find: at HD ray counts numpy's threaded Accelerate matmul
segfaults next to torch's OpenMP - see the workaround comment in
`cameras.generate_rays`.)

The real capture's off-pose renders stay clean (no nebula regression -
checked interpolated poses), so the +3.7 dB is generalization, not
memorization. Raising the model caps (max_resolution 512, hashmap 2^18,
used for lego) bought only +0.1 dB at 100x100 - the image resolution,
view count, and regularization are the remaining quality ceiling, not
the model: more/higher-res photos is the only big lever left for the
real scene.

## Deviations from NVIDIA's instant-ngp

Matches the reference CUDA source (tiny-cuda-nn `grid.h` /
`common_device.h`, instant-ngp `nerf_network.h`): the coherent-prime hash
(`1, 2654435761, 805459861`), dense collision-free indexing for levels
whose full grid fits the table (tcnn's `grid_index`), the per-level
growth-factor formula, the degree-4 SH basis, exponential (trunc_exp)
density activation, all 16 density-net outputs feeding the color net, and
the MLP shapes (density 32→64→16, color 32→64→64→3, ReLU).

Deliberate simplifications (train and render sides are self-consistent,
so none affect correctness of the port):

- hash table size 2^17 (vs. reference default 2^19) and `max_resolution`
  256 (vs. 1024+) — right-sized capacity for a 17-photo, 200px-wide
  training set; more capacity just memorizes per-view detail.
- position scaled by `resolution - 1` with no half-voxel stagger (tcnn:
  `scale = 2^(level·log2 b)·N_base − 1`, `pos = fma(scale, pos, 0.5)`).
- uniform 512-sample ray marching in the fixed scene box instead of
  cone-angle-scaled exponential stepping with per-voxel skipping.
- one dense 128³ occupancy grid baked once after training instead of
  NGP's cascaded, EMA-updated bitfield. (For this capture the box is a
  window into a larger room, so every cell holds at least soft backdrop
  density and the grid culls nothing — kept because it's part of the
  algorithm being reimplemented.)
