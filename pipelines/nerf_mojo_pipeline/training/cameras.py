"""Real COLMAP camera loading + pinhole ray generation, shared by the
trainer, the sanity renderer, and the flythrough ray generator. Reads the
poses scripts/extract_checkpoint.py pulled from the original checkpoint
(data/occupancy/transforms.json + dataparser_transforms.json) and maps
them into nerfstudio's normalized scene space.
"""

import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data" / "occupancy"


def load_camera(frame_index=0, target_width=300):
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


def generate_rays(c2w, fx, fy, cx, cy, width, height):
    """Pinhole/OpenGL convention. Returns (origins, directions), each
    (N,3) float32, row-major over the image."""
    ys, xs = np.meshgrid(
        np.arange(height, dtype=np.float32),
        np.arange(width, dtype=np.float32),
        indexing="ij",
    )
    dirs_cam = np.stack(
        [(xs - cx) / fx, -(ys - cy) / fy, -np.ones_like(xs)], axis=-1
    ).reshape(-1, 3)
    # elementwise instead of `dirs_cam @ c2w[:3,:3].T`: at HD ray counts
    # (>100k rows) numpy hands the matmul to threaded Accelerate BLAS,
    # which reliably segfaults next to torch's duplicate OpenMP runtime
    # (the KMP_DUPLICATE_LIB_OK situation); this stays in numpy's own loops
    dirs_world = (dirs_cam[:, None, :] * c2w[None, :3, :3]).sum(-1)
    dirs_world = dirs_world / np.linalg.norm(dirs_world, axis=-1, keepdims=True)
    origins = np.broadcast_to(c2w[:3, 3], dirs_world.shape).copy()
    return origins.astype(np.float32), dirs_world.astype(np.float32)
