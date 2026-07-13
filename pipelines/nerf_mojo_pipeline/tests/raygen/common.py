"""Shared toy ray-generation problem definition (Phase 1).

Single source of truth for the camera parameters, used by the numpy
baseline, the PyTorch/MPS baseline, and cross-checked by hand against the
constants hardcoded in raygen.mojo (Mojo has no easy way to share a Python
module, so the constants must be kept in sync manually - see raygen.mojo's
docstring).

Pinhole camera, OpenGL/NeRF convention: pixel (x, y) -> camera-space ray
direction (px, -py, -1), then rotated into world space by the camera-to-world
rotation matrix R; ray origin is the camera-to-world translation for every
pixel (single camera, all rays share one origin).
"""

import numpy as np

WIDTH = 1024
HEIGHT = 1024
FX = 800.0
FY = 800.0
CX = WIDTH / 2.0
CY = HEIGHT / 2.0

# Camera-to-world: a small fixed rotation (not identity, so the kernel's
# matrix-vector multiply is actually exercised) plus a translation.
_theta = 0.3  # radians, rotation about the Y axis
R_C2W = np.array(
    [
        [np.cos(_theta), 0.0, np.sin(_theta)],
        [0.0, 1.0, 0.0],
        [-np.sin(_theta), 0.0, np.cos(_theta)],
    ],
    dtype=np.float32,
)
T_C2W = np.array([0.1, 0.2, 5.0], dtype=np.float32)

N_RAYS = WIDTH * HEIGHT


def generate_rays_numpy(width=WIDTH, height=HEIGHT):
    """Reference implementation. Returns (origins, directions), each (N,3) float32.

    `width`/`height` only control how many pixels are evaluated (a corner
    crop of the full sensor); FX/FY/CX/CY/R_C2W/T_C2W are unchanged, so this
    can be used to generate a cheap-to-check small-N reference for the same
    camera as the full WIDTHxHEIGHT problem.
    """
    ys, xs = np.meshgrid(
        np.arange(height, dtype=np.float32),
        np.arange(width, dtype=np.float32),
        indexing="ij",
    )
    dirs_cam = np.stack(
        [
            (xs - CX) / FX,
            -(ys - CY) / FY,
            -np.ones_like(xs),
        ],
        axis=-1,
    ).reshape(-1, 3)

    dirs_world = dirs_cam @ R_C2W.T
    norm = np.linalg.norm(dirs_world, axis=-1, keepdims=True)
    dirs_world = dirs_world / norm

    origins = np.broadcast_to(T_C2W, dirs_world.shape).copy()
    return origins.astype(np.float32), dirs_world.astype(np.float32)
