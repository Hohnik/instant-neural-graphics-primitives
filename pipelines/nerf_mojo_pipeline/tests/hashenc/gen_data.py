"""Writes the shared hash tables + query points to raw float32 binary files
under data/hashenc/ so the Mojo implementation and tests can load the exact
same data as the numpy/PyTorch baselines (Mojo can't import common.py
directly). Deterministic (fixed seed in common.py), so this only needs to
be re-run if the toy problem definition in common.py changes.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import generate_hash_tables, generate_points

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "hashenc"


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    hash_tables = generate_hash_tables()
    points = generate_points()

    hash_tables.tofile(DATA_DIR / "hash_tables.bin")
    points.tofile(DATA_DIR / "points.bin")
    print(
        f"wrote {DATA_DIR / 'hash_tables.bin'}: {hash_tables.shape} {hash_tables.dtype}"
    )
    print(f"wrote {DATA_DIR / 'points.bin'}: {points.shape} {points.dtype}")


if __name__ == "__main__":
    main()
