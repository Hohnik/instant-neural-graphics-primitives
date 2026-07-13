"""Shared occupancy-grid-gated ray marching problem definition (Phase 5).

Uses REAL data extracted from the trained checkpoint (extract_checkpoint.py):
- the real 4-level cascaded occupancy grid (128^3 binary occupancy per
  level, nested AABBs from [-1,1]^3 out to [-8,8]^3 - nerfacc's standard
  scheme, also used by nerfstudio's instant-ngp model)
- one real camera's intrinsics/extrinsics (transforms.json), downscaled to
  a toy resolution and reprojected into the same normalized scene-box
  space the occupancy grid lives in (dataparser_transforms.json's
  similarity transform - see MOJO_NGP_PLAN.md SS7 Phase 5 for why this
  matters: the raw poses are in metric/COLMAP space, the occupancy grid
  is in nerfstudio's auto-scaled scene box).

What's still a placeholder: per-sample sigma/density and rgb. The real
values live inside tinycudann's opaquely-packed hash-grid+MLP parameter
tensor, which isn't safely extractable here (see extract_checkpoint.py's
docstring) - so this phase uses a cheap synthetic density field (a soft
function of position) standing in for "whatever the real network would
have computed", which is enough to exercise and measure the actual thing
being tested: how much compute empty-space skipping avoids, and whether
skipping it is faster in Mojo than checking-and-masking it in numpy/torch.

The physical quantity being tested: for each ray, march MAX_SAMPLES
candidate positions between the near/far intersection with the occupancy
grid's outermost AABB; a sample only gets a (placeholder) sigma/rgb
evaluation and composited if its cell is occupied - unoccupied samples are
skipped entirely, which is the actual point of an occupancy grid (avoid
paying for the - in reality expensive, Phase 2+3 - network evaluation in
empty space).
"""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent.parent / "data" / "occupancy"

MAX_SAMPLES = 1024  # matches the real config's max_num_samples_per_ray
EPSILON = 1e-4  # transmittance early-termination threshold (matches Phase 4)

TOY_WIDTH = 256
TOY_HEIGHT = 192
N_RAYS = TOY_WIDTH * TOY_HEIGHT

SEED = 3456


def load_occupancy_grid():
    data = np.load(DATA_DIR / "occupancy_grid.npz")
    return data["resolution"], data["aabbs"], data["binaries"]


def load_camera(frame_index=0, target_width=TOY_WIDTH):
    """Returns (c2w (3,4) float32 in normalized scene-box space, fx, fy, cx, cy)
    for one real camera, with intrinsics downscaled so the image is
    target_width wide (height follows from the original aspect ratio)."""
    with (DATA_DIR / "transforms.json").open() as f:
        transforms = json.load(f)
    with (DATA_DIR / "dataparser_transforms.json").open() as f:
        dp = json.load(f)

    frame = transforms["frames"][frame_index]
    c2w_raw = np.array(frame["transform_matrix"], dtype=np.float64)  # (4,4)

    transform_3x4 = np.array(dp["transform"], dtype=np.float64)  # (3,4)
    scale = float(dp["scale"])

    c2w_new = transform_3x4 @ c2w_raw  # (3,4) @ (4,4) -> (3,4)
    c2w_new[:, 3] *= scale

    downscale = target_width / transforms["w"]
    fx = transforms["fl_x"] * downscale
    fy = transforms["fl_y"] * downscale
    cx = transforms["cx"] * downscale
    cy = transforms["cy"] * downscale

    return (
        c2w_new.astype(np.float32),
        np.float32(fx),
        np.float32(fy),
        np.float32(cx),
        np.float32(cy),
    )


def generate_rays(c2w, fx, fy, cx, cy, width=TOY_WIDTH, height=TOY_HEIGHT):
    """Same pinhole/OpenGL convention as Phase 1. Returns (origins, directions),
    each (N,3) float32."""
    ys, xs = np.meshgrid(
        np.arange(height, dtype=np.float32),
        np.arange(width, dtype=np.float32),
        indexing="ij",
    )
    dirs_cam = np.stack(
        [(xs - cx) / fx, -(ys - cy) / fy, -np.ones_like(xs)], axis=-1
    ).reshape(-1, 3)
    dirs_world = dirs_cam @ c2w[:3, :3].T
    dirs_world = dirs_world / np.linalg.norm(dirs_world, axis=-1, keepdims=True)
    origins = np.broadcast_to(c2w[:3, 3], dirs_world.shape).copy()
    return origins.astype(np.float32), dirs_world.astype(np.float32)


def synthetic_sigma_rgb(points):
    """Placeholder standing in for the real (unextractable) network
    evaluation - see module docstring. A smooth, deterministic function of
    position so results are at least reproducible and non-trivial, not a
    real density field. points: (N,3) float32."""
    r2 = np.sum(points * points, axis=-1)
    sigma = 4.0 * np.exp(-r2 * 2.0)
    rgb = 0.5 + 0.5 * np.sin(points * 5.0)
    return sigma.astype(np.float32), rgb.astype(np.float32)


def ray_aabb_intersect(origins, directions, aabb_lo, aabb_hi):
    """Slab method. Returns (t_near, t_far) float32 (N,), t_near clipped to >= 0."""
    inv_d = 1.0 / np.where(directions == 0, 1e-8, directions)
    t0 = (aabb_lo - origins) * inv_d
    t1 = (aabb_hi - origins) * inv_d
    t_min = np.minimum(t0, t1)
    t_max = np.maximum(t0, t1)
    t_near = np.max(t_min, axis=-1)
    t_far = np.min(t_max, axis=-1)
    t_near = np.maximum(t_near, 0.0)
    return t_near.astype(np.float32), t_far.astype(np.float32)


def march_composite_numpy(
    origins, directions, resolution, aabbs, binaries, max_samples=MAX_SAMPLES
):
    """Reference implementation. Marches max_samples uniform steps between
    the ray/outermost-AABB intersection, masking (not skipping) unoccupied
    samples' contribution - matches how a batched/vectorized CPU or GPU
    framework baseline has to work (every candidate position gets the full
    "network" evaluation; occupancy just zeroes out its contribution
    afterward). Returns (N,3) float32 color."""
    n = origins.shape[0]
    lo = aabbs[-1, :3]
    hi = aabbs[-1, 3:]
    t_near, t_far = ray_aabb_intersect(origins, directions, lo, hi)
    step = (t_far - t_near) / max_samples

    T = np.ones(n, dtype=np.float32)
    color = np.zeros((n, 3), dtype=np.float32)

    for s in range(max_samples):
        t = t_near + (s + 0.5) * step
        points = origins + directions * t[:, None]
        occ = occupancy_lookup_numpy(points, resolution, aabbs, binaries)

        sigma, rgb = synthetic_sigma_rgb(points)
        alpha = (1.0 - np.exp(-sigma * step)) * occ
        weight = T * alpha
        color += weight[:, None] * rgb
        T *= 1.0 - alpha

    return color


def occupancy_lookup_numpy(points, resolution, aabbs, binaries):
    """For each point, find the finest level whose AABB contains it and
    look up occupancy there; unoccupied (or outside every level) if none
    match. points: (N,3). Returns (N,) bool."""
    n = points.shape[0]
    occupied = np.zeros(n, dtype=np.bool_)
    resolved = np.zeros(n, dtype=np.bool_)
    res = int(resolution[0])
    for level in range(aabbs.shape[0]):
        lo = aabbs[level, :3]
        hi = aabbs[level, 3:]
        inside = np.all((points >= lo) & (points < hi), axis=-1) & ~resolved
        if not np.any(inside):
            continue
        norm = (points[inside] - lo) / (hi - lo)
        idx = np.clip((norm * res).astype(np.int64), 0, res - 1)
        occupied[inside] = binaries[level, idx[:, 0], idx[:, 1], idx[:, 2]]
        resolved |= inside
    return occupied
