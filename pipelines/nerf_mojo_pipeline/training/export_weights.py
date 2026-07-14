"""Exports our own trained model (train.py's checkpoint) to plain float32
.bin files under data/weights/own/, in a layout we fully control (nothing
to reverse-engineer - this is the whole point of training it ourselves).
Also bakes an occupancy grid from this same model for the Mojo renderer's
empty-space skipping (see build_occupancy_grid's docstring).

Layout (each a separate file, row-major, nn.Linear's own (out,in) weight
convention, with bias):
  hash_tables.bin      : (16, table_size, 2) flat
  density_w1.bin       : (64, 32)   density_b1.bin: (64,)
  density_w2.bin       : (16, 64)   density_b2.bin: (16,)
  color_w1.bin         : (64, 32)   color_b1.bin:   (64,)
  color_wh.bin         : (64, 64)   color_bh.bin:   (64,)
  color_wout.bin       : (3, 64)    color_bout.bin: (3,)
  occupancy_grid.bin   : (128, 128, 128) flat, 1.0/0.0 float32
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import NGPModel

REPO_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_PATH = REPO_ROOT / "data" / "weights" / "own_model.pt"
OUT_DIR = REPO_ROOT / "data" / "weights" / "own"

GRID_RES = 128
# instant-ngp's own occupancy threshold (NERF_MIN_OPTICAL_THICKNESS,
# 0.01). For THIS capture the whole box stays above it: the box is a
# window into a larger real room, so every cell carries at least a soft
# backdrop density (the printed occupied fraction ~1.0 is expected, the
# grid simply culls nothing here). Raising the threshold would trade the
# soft backdrop for a black background, not fix anything.
SIGMA_THRESHOLD = 0.01


def save(name, tensor):
    arr = tensor.detach().cpu().numpy().astype(np.float32)
    arr.tofile(OUT_DIR / f"{name}.bin")
    print(f"  {name}.bin: {arr.shape}")


def build_occupancy_grid(model):
    """Bakes a single-level dense occupancy grid from OUR model's own
    density field, replacing the old tcnn-checkpoint's 4-level cascaded
    grid (which doesn't correspond to this model's occupied region at
    all). One level is enough here: unlike nerfacc's
    cascaded scheme (built for unbounded scenes), our model has a single
    fixed [-1.5,1.5]^3 box (see model.py's docstring), so there's nothing
    for extra cascade levels to cover.

    Grid indexing matches src/own_nerf.mojo's occupancy lookup: point in
    the model's [0,1]^3 normalized space -> ix*GRID_RES*GRID_RES + iy*GRID_RES + iz.
    """
    centers = (torch.arange(GRID_RES) + 0.5) / GRID_RES
    ix, iy, iz = torch.meshgrid(centers, centers, centers, indexing="ij")
    points = torch.stack([ix, iy, iz], dim=-1).reshape(-1, 3)
    directions = torch.zeros_like(points)
    directions[:, 2] = 1.0  # direction is irrelevant to sigma, any unit vector works

    with torch.no_grad():
        sigma, _ = model(points, directions)
    occupied = (
        (sigma > SIGMA_THRESHOLD).float().numpy().reshape(GRID_RES, GRID_RES, GRID_RES)
    )
    occupied.tofile(OUT_DIR / "occupancy_grid.bin")
    print(
        f"  occupancy_grid.bin: {occupied.shape}, occupied fraction {occupied.mean():.4f}"
    )


def main():
    model = NGPModel()
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location="cpu"))
    model.eval()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"exporting to {OUT_DIR}/")
    save("hash_tables", model.encoding.tables)
    save("density_w1", model.density_mlp[0].weight)
    save("density_b1", model.density_mlp[0].bias)
    save("density_w2", model.density_mlp[2].weight)
    save("density_b2", model.density_mlp[2].bias)
    save("color_w1", model.color_mlp[0].weight)
    save("color_b1", model.color_mlp[0].bias)
    save("color_wh", model.color_mlp[2].weight)
    save("color_bh", model.color_mlp[2].bias)
    save("color_wout", model.color_mlp[4].weight)
    save("color_bout", model.color_mlp[4].bias)

    # Also concatenate the (small) MLP weights into one blob, in a fixed
    # order, so the Mojo kernel can load+cache them with a single file
    # read instead of ten - the hash tables (16MB) stay separate since
    # they're too big for threadgroup memory and are read from device
    # memory directly regardless.
    mlp_blob = np.concatenate(
        [
            model.density_mlp[0].weight.detach().numpy().flatten(),
            model.density_mlp[0].bias.detach().numpy().flatten(),
            model.density_mlp[2].weight.detach().numpy().flatten(),
            model.density_mlp[2].bias.detach().numpy().flatten(),
            model.color_mlp[0].weight.detach().numpy().flatten(),
            model.color_mlp[0].bias.detach().numpy().flatten(),
            model.color_mlp[2].weight.detach().numpy().flatten(),
            model.color_mlp[2].bias.detach().numpy().flatten(),
            model.color_mlp[4].weight.detach().numpy().flatten(),
            model.color_mlp[4].bias.detach().numpy().flatten(),
        ]
    ).astype(np.float32)
    mlp_blob.tofile(OUT_DIR / "mlp_weights.bin")
    print(
        f"  mlp_weights.bin: {mlp_blob.shape} (concatenated: density_w1,b1,w2,b2,color_w1,b1,wh,bh,wout,bout)"
    )

    build_occupancy_grid(model)

    print("\nresolutions per level:", model.encoding.resolutions)
    print("table_size per level:", model.encoding.table_size)


if __name__ == "__main__":
    main()
