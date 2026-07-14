"""Renders one training-camera view with our own trained model (directly
in PyTorch, no Mojo yet) as a sanity check before porting to Mojo."""

import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cameras import generate_rays, load_camera  # noqa: E402
from dataset import SCENE_AABB_HI, SCENE_AABB_LO  # noqa: E402
from model import NGPModel  # noqa: E402
from train import CHECKPOINT_PATH, render_rays  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent


def main():
    device = torch.device("mps")
    model = NGPModel().to(device)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    model.eval()

    aabb_lo = torch.from_numpy(SCENE_AABB_LO).to(device)
    aabb_hi = torch.from_numpy(SCENE_AABB_HI).to(device)

    width, height = 200, 150
    c2w, fx, fy, cx, cy = load_camera(0, target_width=width)
    origins, directions = generate_rays(c2w, fx, fy, cx, cy, width=width, height=height)
    origins = torch.from_numpy(origins).to(device)
    directions = torch.from_numpy(directions).to(device)

    with torch.no_grad():
        chunks = []
        chunk_size = 8192
        for i in range(0, origins.shape[0], chunk_size):
            chunk = render_rays(
                model,
                origins[i : i + chunk_size],
                directions[i : i + chunk_size],
                aabb_lo,
                aabb_hi,
                n_samples=192,
            )
            chunks.append(chunk)
        color = torch.cat(chunks, dim=0)

    from PIL import Image

    img = np.clip(color.cpu().numpy(), 0, 1).reshape(height, width, 3)
    img = (img * 255).astype(np.uint8)
    out_path = REPO_ROOT / "renders" / "own_model_check.png"
    Image.fromarray(img).save(out_path)
    print(f"saved to {out_path}")


if __name__ == "__main__":
    main()
