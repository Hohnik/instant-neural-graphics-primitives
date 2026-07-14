"""Numpy reference evaluator reading the exported data/weights/own/*.bin
files directly (not the .pt checkpoint) - ground truth for checking the
Mojo port produces the same numbers from the same files Mojo will read.
"""

from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = REPO_ROOT / "data" / "weights" / "own"

N_LEVELS = 16
TABLE_SIZE = 131072
FEATURES_PER_LEVEL = 2
RESOLUTIONS = [16, 19, 23, 28, 34, 40, 49, 58, 70, 84, 102, 122, 147, 177, 213, 256]
PRIME2 = np.uint32(2654435761)
PRIME3 = np.uint32(805459861)
GEO_FEAT_DIM = 16  # full density-net output, density logit included

# object-centered scene box - must match training/dataset.py
AABB_LO = np.array([-0.95, -1.05, -2.9], dtype=np.float32)
AABB_HI = np.array([1.05, 0.95, -0.9], dtype=np.float32)


def load():
    w = {}
    w["hash_tables"] = np.fromfile(
        WEIGHTS_DIR / "hash_tables.bin", dtype=np.float32
    ).reshape(N_LEVELS, TABLE_SIZE, 2)
    w["density_w1"] = np.fromfile(
        WEIGHTS_DIR / "density_w1.bin", dtype=np.float32
    ).reshape(64, 32)
    w["density_b1"] = np.fromfile(WEIGHTS_DIR / "density_b1.bin", dtype=np.float32)
    w["density_w2"] = np.fromfile(
        WEIGHTS_DIR / "density_w2.bin", dtype=np.float32
    ).reshape(16, 64)
    w["density_b2"] = np.fromfile(WEIGHTS_DIR / "density_b2.bin", dtype=np.float32)
    w["color_w1"] = np.fromfile(WEIGHTS_DIR / "color_w1.bin", dtype=np.float32).reshape(
        64, 32
    )
    w["color_b1"] = np.fromfile(WEIGHTS_DIR / "color_b1.bin", dtype=np.float32)
    w["color_wh"] = np.fromfile(WEIGHTS_DIR / "color_wh.bin", dtype=np.float32).reshape(
        64, 64
    )
    w["color_bh"] = np.fromfile(WEIGHTS_DIR / "color_bh.bin", dtype=np.float32)
    w["color_wout"] = np.fromfile(
        WEIGHTS_DIR / "color_wout.bin", dtype=np.float32
    ).reshape(3, 64)
    w["color_bout"] = np.fromfile(WEIGHTS_DIR / "color_bout.bin", dtype=np.float32)
    return w


def sh_encode_degree4(d):
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    xy, xz, yz = x * y, x * z, y * z
    x2, y2, z2 = x * x, y * y, z * z
    out = np.empty((d.shape[0], 16), dtype=np.float32)
    out[:, 0] = 0.28209479177387814
    out[:, 1] = -0.48860251190291987 * y
    out[:, 2] = 0.48860251190291987 * z
    out[:, 3] = -0.48860251190291987 * x
    out[:, 4] = 1.0925484305920792 * xy
    out[:, 5] = -1.0925484305920792 * yz
    out[:, 6] = 0.94617469575755997 * z2 - 0.31539156525251999
    out[:, 7] = -1.0925484305920792 * xz
    out[:, 8] = 0.54627421529603959 * x2 - 0.54627421529603959 * y2
    out[:, 9] = 0.59004358992664352 * y * (-3.0 * x2 + y2)
    out[:, 10] = 2.8906114426405538 * xy * z
    out[:, 11] = 0.45704579946446572 * y * (1.0 - 5.0 * z2)
    out[:, 12] = 0.3731763325901154 * z * (5.0 * z2 - 3.0)
    out[:, 13] = 0.45704579946446572 * x * (1.0 - 5.0 * z2)
    out[:, 14] = 1.4453057213202769 * z * (x2 - y2)
    out[:, 15] = 0.59004358992664352 * x * (-x2 + 3.0 * y2)
    return out


def hash_encode(points01, w):
    n = points01.shape[0]
    feat = np.zeros((n, N_LEVELS * FEATURES_PER_LEVEL), dtype=np.float32)
    for level, resolution in enumerate(RESOLUTIONS):
        table = w["hash_tables"][level]
        scaled = points01 * (resolution - 1)
        ijk0 = np.clip(np.floor(scaled).astype(np.int64), 0, resolution - 2)
        frac = scaled - ijk0

        acc = np.zeros((n, FEATURES_PER_LEVEL), dtype=np.float32)
        for corner in range(8):
            dx, dy, dz = corner & 1, (corner >> 1) & 1, (corner >> 2) & 1
            ci = (ijk0[:, 0] + dx).astype(np.uint32)
            cj = (ijk0[:, 1] + dy).astype(np.uint32)
            ck = (ijk0[:, 2] + dz).astype(np.uint32)
            if resolution**3 <= TABLE_SIZE:
                # dense (collision-free) indexing while the grid fits the table
                idx = (
                    ci.astype(np.int64)
                    + cj.astype(np.int64) * resolution
                    + ck.astype(np.int64) * resolution * resolution
                )
            else:
                idx = (
                    (ci ^ (cj * PRIME2) ^ (ck * PRIME3)) % np.uint32(TABLE_SIZE)
                ).astype(np.int64)

            wx = frac[:, 0] if dx == 1 else (1.0 - frac[:, 0])
            wy = frac[:, 1] if dy == 1 else (1.0 - frac[:, 1])
            wz = frac[:, 2] if dz == 1 else (1.0 - frac[:, 2])
            weight = (wx * wy * wz).astype(np.float32)

            acc += weight[:, None] * table[idx]
        feat[:, level * 2 : level * 2 + 2] = acc
    return feat


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def evaluate(points, directions, w):
    normalized = (points - AABB_LO) / (AABB_HI - AABB_LO)
    valid = np.all((normalized >= 0) & (normalized <= 1), axis=-1)
    normalized = np.clip(normalized, 0.0, 1.0)

    feat = hash_encode(normalized, w)
    h1 = np.maximum(feat @ w["density_w1"].T + w["density_b1"], 0.0)
    h2 = h1 @ w["density_w2"].T + w["density_b2"]
    density_raw = h2[:, 0]
    sigma = np.exp(density_raw - 1.0) * valid.astype(np.float32)

    sh = sh_encode_degree4(directions)
    color_in = np.concatenate([sh, h2], axis=-1)
    c1 = np.maximum(color_in @ w["color_w1"].T + w["color_b1"], 0.0)
    ch = np.maximum(c1 @ w["color_wh"].T + w["color_bh"], 0.0)
    cout = ch @ w["color_wout"].T + w["color_bout"]
    rgb = sigmoid(cout)
    return sigma, rgb


if __name__ == "__main__":
    w = load()
    points = np.array([[0.1, 0.0, -1.9], [-0.2, 0.3, -2.1]], dtype=np.float32)
    directions = np.array([[0, 0, -1], [0, 0, -1]], dtype=np.float32)
    sigma, rgb = evaluate(points, directions, w)
    print("sigma:", sigma)
    print("rgb:", rgb)
