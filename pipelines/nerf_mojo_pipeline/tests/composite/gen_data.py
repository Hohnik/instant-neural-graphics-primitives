"""Writes the shared sigma/rgb sample data to raw float32 binary files
under data/composite/ so the Mojo implementation and tests can load the
exact same data as the numpy/PyTorch baselines. sigma.bin is
(N_RAYS, SAMPLES_PER_RAY) row-major. rgb.bin is
(N_RAYS, SAMPLES_PER_RAY, 3) row-major.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import generate_samples

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "composite"


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    sigma, rgb = generate_samples()
    sigma.tofile(DATA_DIR / "sigma.bin")
    rgb.tofile(DATA_DIR / "rgb.bin")
    print(f"wrote sigma.bin: {sigma.shape} {sigma.dtype} ({sigma.nbytes} bytes)")
    print(f"wrote rgb.bin: {rgb.shape} {rgb.dtype} ({rgb.nbytes} bytes)")


if __name__ == "__main__":
    main()
