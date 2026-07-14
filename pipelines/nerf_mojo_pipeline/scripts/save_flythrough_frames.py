import numpy as np
from pathlib import Path
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
FRAME_WIDTH, FRAME_HEIGHT = 300, 225  # match generate_flythrough_rays.py

# frame count is inferred from the file size, so this stays correct no
# matter what N_FRAMES the kernel / ray generator used
color = np.fromfile(
    REPO_ROOT / "data/pipeline/color_flythrough.bin", dtype=np.float32
).reshape(-1, FRAME_HEIGHT, FRAME_WIDTH, 3)
N_FRAMES = color.shape[0]

out_dir = REPO_ROOT / "renders/flythrough_frames"
out_dir.mkdir(parents=True, exist_ok=True)
for i, frame in enumerate(color):
    img = (np.clip(frame, 0, 1) * 255).astype(np.uint8)
    # The training photos were shot with EXIF orientation 6 (phone held
    # sideways) and the training pipeline never applied it, so the model -
    # and therefore every render - is rotated 90deg. Rotate the output back
    # 90deg CW here so the final video shows the figurine upright.
    img = np.rot90(img, k=-1)
    Image.fromarray(img).save(out_dir / f"frame_{i:04d}.png")
print(f"wrote {N_FRAMES} frames to {out_dir}")
