"""Shared toy tiny-MLP problem definition (Phase 3).

2-layer MLP (3 weight matrices): INPUT_DIM -> HIDDEN_DIM -> HIDDEN_DIM ->
OUTPUT_DIM, ReLU on the two hidden layers, linear (no activation) output
-- matches the shape of instant-ngp's density/color MLP head (small,
narrow, a handful of layers) without the sigmoid/exp output-specific
activations, which aren't relevant to the memory-traffic question this
phase is testing.

INPUT_DIM=32 matches a plausible concatenated hash-encoding output width
(Phase 2 used 4 levels x F=2 = 8; real instant-ngp configs use more levels
and/or feature dims to reach ~32). N_ROWS=1,000,000 matches Phase 1/2's
problem scale.
"""

import numpy as np

INPUT_DIM = 32
HIDDEN_DIM = 64
OUTPUT_DIM = 4
N_ROWS = 1_000_000

SEED = 5678


def generate_weights():
    rng = np.random.default_rng(SEED)

    def xavier(fan_in, fan_out):
        limit = np.sqrt(6.0 / (fan_in + fan_out))
        return rng.uniform(-limit, limit, size=(fan_in, fan_out)).astype(np.float32)

    w1 = xavier(INPUT_DIM, HIDDEN_DIM)
    b1 = np.zeros(HIDDEN_DIM, dtype=np.float32)
    w2 = xavier(HIDDEN_DIM, HIDDEN_DIM)
    b2 = np.zeros(HIDDEN_DIM, dtype=np.float32)
    w3 = xavier(HIDDEN_DIM, OUTPUT_DIM)
    b3 = np.zeros(OUTPUT_DIM, dtype=np.float32)
    return w1, b1, w2, b2, w3, b3


def generate_input(n_rows=N_ROWS, seed=SEED + 1):
    rng = np.random.default_rng(seed)
    return rng.uniform(-1.0, 1.0, size=(n_rows, INPUT_DIM)).astype(np.float32)


def mlp_forward_numpy(x, weights):
    w1, b1, w2, b2, w3, b3 = weights
    h1 = np.maximum(x @ w1 + b1, 0.0)
    h2 = np.maximum(h1 @ w2 + b2, 0.0)
    out = h2 @ w3 + b3
    return out.astype(np.float32)
