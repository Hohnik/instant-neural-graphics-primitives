"""Splits src/pipeline.mojo's flat data/pipeline/color.bin output back into
per-frame PNGs under renders/. Simple Reinhard-ish tonemap
(color / (1 + color)) then gamma 2.2, since the placeholder density field
isn't calibrated to any particular exposure - this is about visually
confirming the pipeline produces a coherent image per real camera, not
photometric accuracy.
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frames import FRAME_HEIGHT, FRAME_WIDTH, num_real_frames

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data" / "pipeline"
OUTPUT_DIR = REPO_ROOT / "renders"


def main():
    n_frames = num_real_frames()
    color = np.fromfile(DATA_DIR / "color.bin", dtype=np.float32)
    color = color.reshape(n_frames, FRAME_HEIGHT, FRAME_WIDTH, 3)

    OUTPUT_DIR.mkdir(exist_ok=True)
    for i in range(n_frames):
        frame = color[i]
        tonemapped = frame / (1.0 + frame)
        gamma_corrected = np.clip(tonemapped, 0.0, 1.0) ** (1.0 / 2.2)
        img = (gamma_corrected * 255).astype(np.uint8)
        Image.fromarray(img).save(OUTPUT_DIR / f"frame_{i:02d}.png")

    print(f"wrote {n_frames} PNGs to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
