"""Shared toy volume-compositing problem definition (Phase 4).

Standard NeRF-style alpha compositing along a ray:
  alpha_i     = 1 - exp(-sigma_i * delta)
  T_i         = prod_{j<i} (1 - alpha_j)      (transmittance before sample i)
  weight_i    = T_i * alpha_i
  color(ray)  = sum_i weight_i * rgb_i

`delta` (distance between consecutive samples) is fixed for every sample in
this toy problem - real NeRF varies it per-sample based on ray parameterization,
but that's an orthogonal detail to what this phase is testing (parallel
across rays, sequential + early-terminable within a ray).

This is parallel-across-rays (each ray is independent - good GPU fit) but
sequential-within-a-ray (each sample's transmittance depends on all earlier
samples - the opposite of Phase 1/2's fully-parallel elementwise pattern).
Early termination (stop once transmittance drops below EPSILON, since
remaining samples contribute negligibly) doesn't vectorize cleanly in
numpy/torch (no data-dependent early exit across a batch dimension), but is
natural for a GPU thread's own sequential control flow - that's the
comparison this phase is designed to surface.
"""

import numpy as np

N_RAYS = 100_000
SAMPLES_PER_RAY = 128
DELTA = 1.0 / SAMPLES_PER_RAY
EPSILON = 1e-4

SEED = 9012


def generate_samples(n_rays=N_RAYS, seed=SEED):
    rng = np.random.default_rng(seed)
    # sigma: density, non-negative, exponential-ish spread typical of a
    # partially-occupied volume (most samples low density, some high).
    sigma = rng.exponential(scale=2.0, size=(n_rays, SAMPLES_PER_RAY)).astype(
        np.float32
    )
    rgb = rng.uniform(0.0, 1.0, size=(n_rays, SAMPLES_PER_RAY, 3)).astype(np.float32)
    return sigma, rgb


def composite_numpy(sigma, rgb, delta=DELTA):
    """Reference implementation - full cumprod transmittance, no early exit
    (early exit doesn't vectorize cleanly across the batch dimension)."""
    alpha = 1.0 - np.exp(-sigma * delta)
    one_minus_alpha = 1.0 - alpha
    # T_i = prod_{j<i}(1 - alpha_j); shift so index 0 has T=1 (no prior samples).
    T = np.cumprod(one_minus_alpha, axis=1)
    T = np.concatenate(
        [np.ones((sigma.shape[0], 1), dtype=np.float32), T[:, :-1]], axis=1
    )
    weight = T * alpha
    color = np.sum(weight[:, :, None] * rgb, axis=1)
    return color.astype(np.float32)
