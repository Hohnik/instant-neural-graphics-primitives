"""Loads the real training photos + real COLMAP camera poses for our own
training loop. Uses data/training_images/images_4/ - a 1/4-resolution
copy of the real photos pulled from the same Modal volume, with filenames
(frame_00001.JPG etc.) that directly match transforms.json's frame
references (our own data/images/*.JPG use the original upload filenames,
which nerfstudio's COLMAP step renamed - images_4/ avoids needing to
reverse-engineer that renaming).
"""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cameras import generate_rays, load_camera

REPO_ROOT = Path(__file__).resolve().parent.parent
IMAGES_DIR = REPO_ROOT / "data" / "training_images" / "images_4"
TRANSFORMS_PATH = REPO_ROOT / "data" / "occupancy" / "transforms.json"

TRAIN_WIDTH = 200
TRAIN_HEIGHT = 150

# Plain bounded scene box (no MipNeRF-360-style contraction - see
# model.py's docstring for why) in the same normalized space
# cameras.load_camera() already places poses into.
# CENTERED ON THE OBJECT, not the origin: nerfstudio's pose normalization
# centers the CAMERAS at the origin, and this capture looks down at the
# figurine from ~2.0 units above - the object sits at (0.04, -0.06, -1.93)
# (least-squares intersection of all 17 optical axes). The old
# origin-centered [-1.5,1.5]^3 box missed it entirely, forcing the model
# to fake every view as fog billboards inside the box.
SCENE_AABB_LO = np.array([-0.95, -1.05, -2.9], dtype=np.float32)
SCENE_AABB_HI = np.array([1.05, 0.95, -0.9], dtype=np.float32)


def load_training_rays(device, width=TRAIN_WIDTH, height=TRAIN_HEIGHT):
    """Returns (origins, directions, colors) each a flat tensor of all
    pixels from all real training frames, ready for random-batch sampling.
    width/height: training resolution (sources are 2016x1512, so there is
    ~10x headroom above the 200x150 default)."""
    with TRANSFORMS_PATH.open() as f:
        transforms = json.load(f)
    n_frames = len(transforms["frames"])

    all_origins = []
    all_directions = []
    all_colors = []

    for frame_index in range(n_frames):
        c2w, fx, fy, cx, cy = load_camera(frame_index, target_width=width)
        origins, directions = generate_rays(
            c2w, fx, fy, cx, cy, width=width, height=height
        )

        file_name = Path(transforms["frames"][frame_index]["file_path"]).name
        img = (
            Image.open(IMAGES_DIR / file_name)
            .convert("RGB")
            .resize((width, height), Image.BILINEAR)
        )
        colors = np.asarray(img, dtype=np.float32).reshape(-1, 3) / 255.0

        all_origins.append(origins)
        all_directions.append(directions)
        all_colors.append(colors)

    origins = torch.from_numpy(np.concatenate(all_origins, axis=0)).to(device)
    directions = torch.from_numpy(np.concatenate(all_directions, axis=0)).to(device)
    colors = torch.from_numpy(np.concatenate(all_colors, axis=0)).to(device)
    print(
        f"loaded {n_frames} training frames, {origins.shape[0]} total rays ({width}x{height} each)"
    )
    return origins, directions, colors


def sample_batch(origins, directions, colors, batch_size, generator=None):
    idx = torch.randint(
        0, origins.shape[0], (batch_size,), generator=generator, device=origins.device
    )
    return origins[idx], directions[idx], colors[idx]
