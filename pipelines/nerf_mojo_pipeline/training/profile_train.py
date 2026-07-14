"""Component-level timing of one training iteration on MPS: where does
the time actually go? Every block is timed with torch.mps.synchronize()
so GPU work is attributed to the op that queued it (MPS dispatch is
async; without syncing, cost shows up wherever the next sync happens).

Run via `just profile`.
"""

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import SCENE_AABB_HI, SCENE_AABB_LO, load_training_rays, sample_batch
from model import NGPModel
from train import BATCH_SIZE, distortion_loss, render_rays

LAMBDA_DISTORTION = 0.01  # the real scene's config, see train.load_scene
LAMBDA_SPARSITY = 1e-3

WARMUP = 5
REPS = 20


def timed(fn, reps=REPS):
    torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.mps.synchronize()
    return (time.perf_counter() - t0) / reps


def main():
    device = torch.device("mps")
    torch.manual_seed(0)
    origins, directions, colors = load_training_rays(device)
    aabb_lo = torch.from_numpy(SCENE_AABB_LO).to(device)
    aabb_hi = torch.from_numpy(SCENE_AABB_HI).to(device)
    model = NGPModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

    bo, bd, bc = sample_batch(origins, directions, colors, BATCH_SIZE)
    n_points = None

    def full_iteration():
        o, d, c = sample_batch(origins, directions, colors, BATCH_SIZE)
        color, weight, s = render_rays(
            model, o, d, aabb_lo, aabb_hi, return_extras=True
        )
        photo = torch.mean((color - c) ** 2)
        dist = distortion_loss(weight, s)
        rand_pts = torch.rand(BATCH_SIZE, 3, device=device)
        sparsity = model(rand_pts, d)[0].mean()
        loss = photo + LAMBDA_DISTORTION * dist + LAMBDA_SPARSITY * sparsity
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # fixed sample points for the component timings (same count as one iter)
    with torch.no_grad():
        color, weight, s = render_rays(
            model, bo, bd, aabb_lo, aabb_hi, return_extras=True
        )
    pts = torch.rand(bo.shape[0] * 96, 3, device=device)
    dirs = torch.nn.functional.normalize(torch.randn_like(pts), dim=-1)
    n_points = pts.shape[0]

    def fwd_bwd():
        color, weight, s = render_rays(
            model, bo, bd, aabb_lo, aabb_hi, return_extras=True
        )
        loss = torch.mean((color - bc) ** 2) + LAMBDA_DISTORTION * distortion_loss(
            weight, s
        )
        model.zero_grad(set_to_none=True)
        loss.backward()

    results = {}
    for mode in ("eager", "fused"):
        if mode == "fused":
            model.enable_mps_fusion()
        for _ in range(WARMUP):
            full_iteration()
        results[mode] = {
            "full iteration": timed(full_iteration),
            "  network fwd (enc+MLPs+SH)": timed(lambda: model(pts, dirs), reps=REPS),
            "    of which hash encoding": timed(lambda: model.encoding(pts)),
            "  render_rays fwd+bwd (photo+dist)": timed(fwd_bwd),
            "  optimizer.step": timed(lambda: optimizer.step()),
            "  batch sampling": timed(
                lambda: sample_batch(origins, directions, colors, BATCH_SIZE)
            ),
        }

    print(f"\nbatch: {BATCH_SIZE} rays x 96 samples = {n_points} points")
    print(f"{'':38s} {'eager':>10s} {'fused':>10s}")
    for key in results["eager"]:
        print(
            f"{key:38s} {results['eager'][key] * 1e3:8.1f} ms"
            f" {results['fused'][key] * 1e3:8.1f} ms"
        )


if __name__ == "__main__":
    main()
