"""Loads the tiny-NeRF lego dataset (data/synthetic/tiny_nerf_data.npz,
the original NeRF authors' 106-view synthetic capture at 100x100): exact
blender poses (no COLMAP error), empty space around the object (no room
backdrop to fake), white background. The "easy environment" counterpart
to the real 17-photo capture in dataset.py.

Views 100..105 are HELD OUT for evaluation: training PSNR on a many-view
synthetic scene mostly measures memorization; the number that matters is
PSNR on views the model never saw.
"""

from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
NPZ_PATH = REPO_ROOT / "data" / "synthetic" / "tiny_nerf_data.npz"

# the lego bulldozer sits roughly in [-1,1]^2 x [0,1]; a snug box wastes
# less hash-table resolution on empty air than the real scene's room box
SCENE_AABB_LO = np.array([-1.5, -1.5, -0.5], dtype=np.float32)
SCENE_AABB_HI = np.array([1.5, 1.5, 1.5], dtype=np.float32)

N_EVAL_VIEWS = 6


def _rays_for_pose(pose, height, width, focal):
    """Original tiny-NeRF ray convention (OpenGL camera, -z forward)."""
    i, j = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
        indexing="xy",
    )
    dirs = np.stack(
        [(i - width * 0.5) / focal, -(j - height * 0.5) / focal, -np.ones_like(i)],
        axis=-1,
    )
    rays_d = dirs @ pose[:3, :3].T
    rays_d /= np.linalg.norm(rays_d, axis=-1, keepdims=True)
    rays_o = np.broadcast_to(pose[:3, 3], rays_d.shape)
    return rays_o.reshape(-1, 3), rays_d.reshape(-1, 3)


def load_lego(device):
    """Returns (origins, directions, colors) over all TRAINING pixels plus
    a list of held-out eval views [(origins, directions, image_hw3), ...]."""
    data = np.load(NPZ_PATH)
    images, poses, focal = data["images"], data["poses"], float(data["focal"])
    n_views, height, width, _ = images.shape

    def rays(view_range):
        all_o, all_d, all_c = [], [], []
        for v in view_range:
            o, d = _rays_for_pose(poses[v], height, width, focal)
            all_o.append(o)
            all_d.append(d)
            all_c.append(images[v].reshape(-1, 3))
        to = lambda x: torch.from_numpy(  # noqa: E731
            np.concatenate(x).astype(np.float32)
        ).to(device)
        return to(all_o), to(all_d), to(all_c)

    train_views = range(n_views - N_EVAL_VIEWS)
    origins, directions, colors = rays(train_views)
    print(
        f"loaded lego: {n_views - N_EVAL_VIEWS} train views "
        f"({origins.shape[0]} rays), {N_EVAL_VIEWS} held-out eval views"
    )

    eval_views = []
    for v in range(n_views - N_EVAL_VIEWS, n_views):
        o, d = _rays_for_pose(poses[v], height, width, focal)
        eval_views.append(
            (
                torch.from_numpy(o.astype(np.float32)).to(device),
                torch.from_numpy(d.astype(np.float32)).to(device),
                torch.from_numpy(images[v]).to(device),
            )
        )
    return origins, directions, colors, eval_views
