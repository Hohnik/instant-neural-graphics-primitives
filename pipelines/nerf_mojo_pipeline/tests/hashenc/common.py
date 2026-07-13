"""Shared toy multiresolution hash-encoding problem definition (Phase 2).

Mirrors instant-ngp's hash encoding (Muller et al. 2022), simplified:
- N_LEVELS resolutions growing geometrically from BASE_RESOLUTION
- each level has its own feature table of shape (TABLE_SIZE, FEATURE_DIM)
- a level indexes its table *densely* (no collisions) if the number of grid
  corners at that resolution fits within TABLE_SIZE; otherwise it hashes
  corner coordinates into the table with the same spatial hash instant-ngp
  uses (xor of coordinate-prime products, wrapping uint32 arithmetic)
- per point: for each level, trilinearly interpolate the 8 surrounding grid
  corners' features

BASE_RESOLUTION=16 with GROWTH_FACTOR=2 over 4 levels gives resolutions
[16, 32, 64, 128] against TABLE_SIZE=2**14=16384, so level 0 is dense
((16+1)**3 = 4913 <= 16384) and levels 1-3 are hashed ((33)**3 etc. > 16384)
- this exercises both code paths, same as the real algorithm would on a
  real scene.
"""

import numpy as np

N_LEVELS = 4
BASE_RESOLUTION = 16
GROWTH_FACTOR = 2.0
TABLE_SIZE = 2**14
FEATURE_DIM = 2
N_POINTS = 1_000_000

PRIME2 = np.uint32(2654435761)
PRIME3 = np.uint32(805459861)

RESOLUTIONS = [int(BASE_RESOLUTION * GROWTH_FACTOR**level) for level in range(N_LEVELS)]
IS_DENSE = [(res + 1) ** 3 <= TABLE_SIZE for res in RESOLUTIONS]

SEED = 1234


def generate_hash_tables():
    rng = np.random.default_rng(SEED)
    return rng.uniform(-1e-2, 1e-2, size=(N_LEVELS, TABLE_SIZE, FEATURE_DIM)).astype(
        np.float32
    )


def generate_points(n_points=N_POINTS, seed=SEED + 1):
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, 1.0, size=(n_points, 3)).astype(np.float32)


def _hash_index(ci, cj, ck):
    ci_u = ci.astype(np.uint32)
    cj_u = cj.astype(np.uint32) * PRIME2
    ck_u = ck.astype(np.uint32) * PRIME3
    h = ci_u ^ cj_u ^ ck_u
    return (h % np.uint32(TABLE_SIZE)).astype(np.int64)


def hash_encode_numpy(points, hash_tables):
    """Reference implementation. points: (N,3) float32 in [0,1).
    hash_tables: (N_LEVELS, TABLE_SIZE, FEATURE_DIM) float32.
    Returns (N, N_LEVELS*FEATURE_DIM) float32.
    """
    n = points.shape[0]
    outputs = []
    for level in range(N_LEVELS):
        res = RESOLUTIONS[level]
        table = hash_tables[level]

        scaled = points * res
        ijk0 = np.floor(scaled).astype(np.int64)
        ijk0 = np.clip(ijk0, 0, res - 1)
        frac = scaled - ijk0

        feature = np.zeros((n, FEATURE_DIM), dtype=np.float32)
        for corner in range(8):
            dx = corner & 1
            dy = (corner >> 1) & 1
            dz = (corner >> 2) & 1

            ci = ijk0[:, 0] + dx
            cj = ijk0[:, 1] + dy
            ck = ijk0[:, 2] + dz

            if IS_DENSE[level]:
                idx = ci + cj * (res + 1) + ck * (res + 1) * (res + 1)
            else:
                idx = _hash_index(ci, cj, ck)

            wx = frac[:, 0] if dx == 1 else (1.0 - frac[:, 0])
            wy = frac[:, 1] if dy == 1 else (1.0 - frac[:, 1])
            wz = frac[:, 2] if dz == 1 else (1.0 - frac[:, 2])
            weight = (wx * wy * wz).astype(np.float32)

            feature += weight[:, None] * table[idx]
        outputs.append(feature)
    return np.concatenate(outputs, axis=1)
