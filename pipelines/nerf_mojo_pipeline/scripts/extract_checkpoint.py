"""One-time extraction of the REAL, unambiguous parts of the trained
checkpoint downloaded from the `nerf-data` Modal volume (see
MOJO_NGP_PLAN.md SS7 Phase 5 for how it was obtained - no retraining, just
`modal volume get` against an existing 30k-iteration run).

What this pulls out and why:
- occupancy grid (4 cascaded AABB levels x 128^3 binary occupancy): a
  plain boolean tensor, unambiguous to read - directly usable.
- real camera intrinsics/extrinsics (transforms.json): standard
  nerfstudio/COLMAP JSON, directly usable.

What this deliberately does NOT attempt to extract: the hash-grid + MLP
weights (`_model.field.mlp_base.model.params`, a single flat 12.2M-float
tensor). NVIDIA's tinycudann library packs the hash tables and the fused
MLP's weight matrices into that one opaque tensor using a layout that is
only defined in tcnn's CUDA source (padding/interleaving tuned for its
tensor-core kernel) - not safely reverse-engineerable from the Python side,
and tinycudann itself can't be installed on this machine to check (it's a
compiled CUDA extension, needs NVIDIA hardware). Getting this wrong would
silently produce wrong colors, not a crash. See MOJO_NGP_PLAN.md SS7
Phase 5/6 for the full explanation and how the rest of the pipeline works
around this gap.
"""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

CKPT_PATH = Path("/tmp/nerf_export/step-000029999.ckpt")
TRANSFORMS_PATH = Path("/tmp/nerf_export/transforms.json")
DATAPARSER_TRANSFORMS_PATH = Path("/tmp/nerf_export/dataparser_transforms.json")
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "occupancy"


def main():
    if (
        not CKPT_PATH.exists()
        or not TRANSFORMS_PATH.exists()
        or not DATAPARSER_TRANSFORMS_PATH.exists()
    ):
        sys.exit(
            f"Expected checkpoint/transforms at {CKPT_PATH} / {TRANSFORMS_PATH} / "
            f"{DATAPARSER_TRANSFORMS_PATH}.\nDownload them first, e.g.:\n"
            "  modal volume get nerf-data "
            "/outputs/processed/instant-ngp/<run>/nerfstudio_models/<step>.ckpt /tmp/nerf_export/\n"
            "  modal volume get nerf-data /processed/transforms.json /tmp/nerf_export/\n"
            "  modal volume get nerf-data "
            "/outputs/processed/instant-ngp/<run>/dataparser_transforms.json /tmp/nerf_export/"
        )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    sd = ckpt["pipeline"]

    resolution = sd["_model.occupancy_grid.resolution"].numpy().astype(np.int32)
    aabbs = sd["_model.occupancy_grid.aabbs"].numpy().astype(np.float32)
    binaries = sd["_model.occupancy_grid.binaries"].numpy().astype(np.bool_)

    np.savez(
        DATA_DIR / "occupancy_grid.npz",
        resolution=resolution,
        aabbs=aabbs,
        binaries=binaries,
    )
    print(
        f"occupancy grid: {binaries.shape} bool, {aabbs.shape[0]} cascaded AABB levels"
    )
    print(
        f"  occupied fraction per level: {binaries.reshape(binaries.shape[0], -1).mean(axis=1)}"
    )

    with TRANSFORMS_PATH.open() as f:
        transforms = json.load(f)
    (DATA_DIR / "transforms.json").write_text(json.dumps(transforms))
    print(
        f"camera transforms: {len(transforms['frames'])} real frames, "
        f"intrinsics fl_x={transforms['fl_x']:.1f} w={transforms['w']} h={transforms['h']}"
    )

    (DATA_DIR / "dataparser_transforms.json").write_text(
        DATAPARSER_TRANSFORMS_PATH.read_text()
    )
    print(
        "copied dataparser_transforms.json (maps raw poses into the normalized scene-box space)"
    )


if __name__ == "__main__":
    main()
