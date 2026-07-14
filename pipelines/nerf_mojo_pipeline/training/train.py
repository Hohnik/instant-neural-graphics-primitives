"""Trains our own instant-ngp-style model (training/model.py) on the real
photos, entirely in PyTorch/MPS - no nerfstudio, no tinycudann, no CUDA,
no Modal (replaces the failed checkpoint-reverse-engineering approach; see
training/model.py's docstring).

Stratified point sampling within a fixed scene AABB, occupancy-gated
after a warmup (instant-ngp's training-time grid: model evaluation is
skipped at sample points in cells the density EMA marks empty). Standard
NeRF volume-rendering loss (MSE against ground-truth pixels), Adam
optimizer.
"""

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import sample_batch
from model import NGPModel, trunc_exp

REPO_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_PATH = REPO_ROOT / "data" / "weights" / "own_model.pt"

N_SAMPLES = 96
BATCH_SIZE = 2048
LR = 1e-2
# instant-ngp's Adam settings: eps 1e-15 (hash-table entries receive tiny,
# sparse gradients - the default 1e-8 caps their effective step size and
# measurably slows convergence), beta2 0.99 (faster variance adaptation
# under sparse updates)
ADAM_EPS = 1e-15
ADAM_BETAS = (0.9, 0.99)
# exponential LR decay to LR_FINAL_FRACTION * LR over the run: large early
# steps to place geometry, small late steps to resolve detail
LR_FINAL_FRACTION = 0.1


@dataclass
class SceneConfig:
    """Per-scene data + regularization. The regularizers exist to fight
    the severe overfitting a 17-view real capture causes (without them the
    model memorizes the training poses and renders pure "nebula" noise a
    few degrees off any real camera); the 100-view synthetic scene needs
    far less of that medicine, and every unit of it costs sharpness.
    All choices are architecture-preserving, so the exported weight layout
    and the Mojo kernel are unchanged."""

    name: str
    lambda_distortion: float  # mip-NeRF-360: pulls each ray's weight onto a compact surface, killing floaters/fog
    lambda_sparsity: float  # L1 on density at random points (Plenoxels-style): space stays empty unless a photo demands otherwise
    hash_weight_decay: (
        float  # L2 on hash features: discourages high-frequency memorization
    )
    bg_color: (
        float | None
    )  # composite onto this constant background (synthetic scenes have truly empty space; without it the model fakes the white backdrop as fog)
    checkpoint: Path
    # model capacity: the real capture CAPS resolution at 256 as anti-
    # overfitting medicine (17 views); a 100-view synthetic scene can
    # afford finer levels
    model_kwargs: dict = None
    # extra samples drawn from the coarse pass's weight PDF (hierarchical
    # importance sampling); 0 = uniform-only
    n_importance: int = 0


def load_scene(scene: str, device):
    if scene in ("real", "real-hd"):
        from dataset import SCENE_AABB_HI, SCENE_AABB_LO, load_training_rays

        # real-hd: 480x360 instead of 200x150 (sources are 2016x1512) and
        # hierarchical importance sampling - at higher image resolution the
        # extra surface detail the sampler resolves is real signal, not the
        # memorization it was on 100x100 lego. Model caps stay unchanged so
        # the export/Mojo renderer keep working.
        hd = scene == "real-hd"
        origins, directions, colors = load_training_rays(
            device, width=480 if hd else 200, height=360 if hd else 150
        )
        eval_views = []
        cfg = SceneConfig(
            name=scene,
            lambda_distortion=0.01,
            lambda_sparsity=1e-3,
            hash_weight_decay=1e-5,
            bg_color=None,
            checkpoint=CHECKPOINT_PATH,
            n_importance=64 if hd else 0,
        )
    elif scene == "lego":
        from dataset_lego import SCENE_AABB_HI, SCENE_AABB_LO, load_lego

        origins, directions, colors, eval_views = load_lego(device)
        cfg = SceneConfig(
            name="lego",
            lambda_distortion=0.002,
            lambda_sparsity=1e-4,
            hash_weight_decay=0.0,
            # tiny_nerf's images are composited on BLACK (checked pixel
            # values - unlike the full-res blender set's white), which is
            # what empty space renders to anyway, so no bg term needed
            bg_color=None,
            checkpoint=REPO_ROOT / "data" / "weights" / "own_model_lego.pt",
            model_kwargs={"max_resolution": 512, "log2_hashmap_size": 18},
            # hierarchical importance sampling measured OFF here: it
            # optimizes the training objective much harder (train PSNR
            # 28.9 -> 33.1) but at 100x100 the extra surface detail is
            # unconstrained by the images - held-out PSNR DROPPED 28.65
            # -> 28.25 at 2.3x the time. Worth revisiting with
            # higher-resolution data, where the detail is real signal.
            n_importance=0,
        )
    else:
        raise ValueError(f"unknown scene {scene!r}")
    aabb_lo = torch.from_numpy(SCENE_AABB_LO).to(device)
    aabb_hi = torch.from_numpy(SCENE_AABB_HI).to(device)
    return cfg, origins, directions, colors, eval_views, aabb_lo, aabb_hi


def ray_aabb_intersect(origins, directions, lo, hi):
    inv_d = 1.0 / torch.where(
        directions == 0, torch.full_like(directions, 1e-8), directions
    )
    t0 = (lo - origins) * inv_d
    t1 = (hi - origins) * inv_d
    t_min = torch.minimum(t0, t1)
    t_max = torch.maximum(t0, t1)
    t_near = torch.clamp(torch.amax(t_min, dim=-1), min=0.0)
    t_far = torch.amin(t_max, dim=-1)
    return t_near, t_far


# Occupancy-gated sampling (instant-ngp's training-time grid): skip model
# evaluation at sample points whose grid cell the current density field
# marks empty - the majority of the 96 uniform samples per ray. The grid
# is a density EMA rebaked every OCC_UPDATE_EVERY iters (instant-ngp uses
# every 16 with decay 0.95; our rarer rebake uses the same decay). Gating
# only starts after OCC_WARMUP so early training sees the full volume.
OCC_RES = 64
OCC_UPDATE_EVERY = 250
OCC_WARMUP = 500
# instant-ngp decays 0.95 every 16 iters; we rebake every 250, so match
# the equivalent decay rate (0.95^(250/16) ~ 0.45) - with 0.95 per rebake
# the early fog phase's density never decays out of the grid and gating
# never activates (measured: grid stuck above 50% occupied for all 3000)
OCC_EMA_DECAY = 0.45
# gate only when the grid is actually sparse: skipping points pays for its
# compaction overhead (nonzero sync + gathers + index_copy) only below
# ~50% occupancy - early "fog phase" training is FASTER ungated (measured)
OCC_GATE_BELOW = 0.5
# occupied if a full step through the cell would produce alpha > 1e-2
OCC_SIGMA_THRESHOLD = None  # filled in main() from the AABB step size


@torch.no_grad()
def bake_occupancy(model, grid_density, device):
    """EMA-update the density grid from jittered cell-center samples and
    return (grid_density, occupancy_bool)."""
    idx = torch.arange(OCC_RES, device=device).float()
    ii, jj, kk = torch.meshgrid(idx, idx, idx, indexing="ij")
    cells = torch.stack([ii, jj, kk], dim=-1).reshape(-1, 3)
    pts = (cells + torch.rand_like(cells)) / OCC_RES  # normalized [0,1]^3
    feat = model.encoding(pts)
    h = model.density_mlp(feat)
    sigma = trunc_exp.apply(h[:, 0] - 1.0).reshape(OCC_RES, OCC_RES, OCC_RES)
    grid_density = torch.maximum(grid_density * OCC_EMA_DECAY, sigma)
    return grid_density, grid_density > OCC_SIGMA_THRESHOLD


def sample_pdf(bins, weights, n_fine, deterministic=False):
    """Inverse-CDF sampling of the coarse pass's weight distribution
    (original NeRF's hierarchical sampling): draws n_fine new t values
    concentrated where the coarse pass found matter. bins (R, S) are the
    coarse t values, weights (R, S-1) the weight of each interval."""
    weights = weights + 1e-5
    pdf = weights / weights.sum(-1, keepdim=True)
    cdf = torch.cumsum(pdf, dim=-1)
    cdf = torch.cat([torch.zeros_like(cdf[:, :1]), cdf], dim=-1)  # (R, S)

    if deterministic:
        u = torch.linspace(0.5 / n_fine, 1.0 - 0.5 / n_fine, n_fine, device=cdf.device)
        u = u.expand(cdf.shape[0], n_fine).contiguous()
    else:
        u = torch.rand(cdf.shape[0], n_fine, device=cdf.device)

    idx = torch.searchsorted(cdf, u, right=True).clamp(1, cdf.shape[-1] - 1)
    cdf_lo = torch.gather(cdf, 1, idx - 1)
    cdf_hi = torch.gather(cdf, 1, idx)
    bin_lo = torch.gather(bins, 1, idx - 1)
    bin_hi = torch.gather(bins, 1, idx)
    frac = ((u - cdf_lo) / (cdf_hi - cdf_lo).clamp(min=1e-8)).clamp(0.0, 1.0)
    return bin_lo + frac * (bin_hi - bin_lo)


def _eval_points(model, normalized, valid, dirs_flat, occupancy):
    """Evaluate (sigma, rgb) at flat normalized points, occupancy-gated."""
    device = normalized.device
    if occupancy is not None:
        cell = (normalized * OCC_RES).long().clamp(0, OCC_RES - 1)
        live = valid & occupancy[cell[:, 0], cell[:, 1], cell[:, 2]]
        keep = live.nonzero(as_tuple=True)[0]
        sigma = torch.zeros(normalized.shape[0], device=device)
        rgb = torch.zeros(normalized.shape[0], 3, device=device)
        if keep.numel() > 0:
            # round the compacted count up to a coarse bucket (padding with
            # point 0) so the MPS allocator sees a handful of tensor sizes
            # instead of a new one every iteration - unbucketed, driver
            # memory fragments and iterations degrade 84 -> 170+ ms
            bucket = 16384
            padded = ((keep.numel() + bucket - 1) // bucket) * bucket
            keep_p = torch.cat([keep, keep.new_zeros(padded - keep.numel())])
            sigma_k, rgb_k = model(normalized[keep_p], dirs_flat[keep_p])
            sigma = sigma.index_copy(0, keep, sigma_k[: keep.numel()])
            rgb = rgb.index_copy(0, keep, rgb_k[: keep.numel()])
    else:
        sigma, rgb = model(normalized, dirs_flat)
        sigma = sigma * valid.float()
    return sigma, rgb


def _sigma_rgb_at(model, origins, directions, t, aabb_lo, aabb_hi, occupancy):
    """Points along rays at depths t (R, S) -> (sigma (R,S), rgb (R,S,3))."""
    n_rays, n_samples = t.shape
    points = origins[:, None, :] + directions[:, None, :] * t[:, :, None]
    normalized = (points.reshape(-1, 3) - aabb_lo) / (aabb_hi - aabb_lo)
    valid = torch.all((normalized >= 0) & (normalized <= 1), dim=-1)
    normalized = normalized.clamp(0.0, 1.0)
    dirs_flat = directions[:, None, :].expand(-1, n_samples, -1).reshape(-1, 3)
    sigma, rgb = _eval_points(model, normalized, valid, dirs_flat, occupancy)
    return sigma.view(n_rays, n_samples), rgb.view(n_rays, n_samples, 3)


def _composite(sigma, rgb, deltas):
    alpha = 1.0 - torch.exp(-sigma * deltas)
    transmittance = torch.cumprod(
        torch.cat([torch.ones_like(alpha[:, :1]), 1.0 - alpha + 1e-10], dim=1), dim=1
    )[:, :-1]
    weight = transmittance * alpha
    color = torch.sum(weight[:, :, None] * rgb, dim=1)
    return color, weight


def render_rays(
    model,
    origins,
    directions,
    aabb_lo,
    aabb_hi,
    n_samples=N_SAMPLES,
    return_extras=False,
    occupancy=None,
    bg_color=None,
    deterministic=False,
    n_importance=0,
):
    t_near, t_far = ray_aabb_intersect(origins, directions, aabb_lo, aabb_hi)

    n_rays = origins.shape[0]
    device = origins.device
    step = (t_far - t_near) / n_samples
    bin_idx = torch.arange(n_samples, device=device).float()
    # stratified jitter fights bin-quantization bias during TRAINING; at
    # eval it is pure noise - midpoint sampling renders ~0.4 dB better
    if deterministic:
        jitter = torch.full((n_rays, n_samples), 0.5, device=device)
    else:
        jitter = torch.rand(n_rays, n_samples, device=device)
    t = t_near[:, None] + (bin_idx[None, :] + jitter) * step[:, None]

    if n_importance > 0:
        # hierarchical importance sampling (original NeRF, single-model
        # variant): a gradient-free coarse pass finds where the matter is,
        # then n_importance extra samples are drawn from its weight PDF so
        # the gradient pass spends its budget at the surface instead of on
        # empty air / interior
        with torch.no_grad():
            sigma_c, rgb_c = _sigma_rgb_at(
                model, origins, directions, t, aabb_lo, aabb_hi, occupancy
            )
            _, weight_c = _composite(sigma_c, rgb_c, step[:, None])
            t_fine = sample_pdf(
                t, weight_c[:, 1:], n_importance, deterministic=deterministic
            )
        t = torch.sort(torch.cat([t, t_fine], dim=-1), dim=-1).values

    sigma, rgb = _sigma_rgb_at(
        model, origins, directions, t, aabb_lo, aabb_hi, occupancy
    )
    if n_importance > 0:
        # merged samples are non-uniform: use true per-sample spacing
        deltas = torch.cat([t[:, 1:] - t[:, :-1], (t_far[:, None] - t[:, -1:])], dim=-1)
        deltas = deltas.clamp(min=0.0)
    else:
        deltas = step[:, None]
    color, weight = _composite(sigma, rgb, deltas)
    if bg_color is not None:
        color = color + (1.0 - weight.sum(dim=1, keepdim=True)) * bg_color
    if return_extras:
        # per-ray-normalized sample distance s in [0,1], for the distortion loss
        s = (t - t_near[:, None]) / (t_far - t_near).clamp(min=1e-8)[:, None]
        return color, weight, s
    return color


def distortion_loss(weight, s):
    """mip-NeRF-360 distortion regularizer (linear-time form): penalizes
    weight mass that is spread out along a ray, encouraging each ray to
    commit to a single compact surface. This is the standard cure for the
    floaters and semi-transparent fog that sparse-view NeRFs hallucinate.
    weight, s: (R, S), s = normalized sample distance in [0,1]."""
    ds = 1.0 / weight.shape[-1]
    loss_uni = (weight**2 * ds).sum(-1) / 3.0
    w_cumsum = torch.cumsum(weight, dim=-1)
    ws_cumsum = torch.cumsum(weight * s, dim=-1)
    loss_bi = 2.0 * (weight * (s * w_cumsum - ws_cumsum)).sum(-1)
    return (loss_bi + loss_uni).mean()


@torch.no_grad()
def eval_psnr(
    model, eval_views, aabb_lo, aabb_hi, bg_color, occupancy=None, n_importance=0
):
    """Mean PSNR over full held-out views (the honest number - training
    PSNR on a many-view scene mostly measures memorization)."""
    total = 0.0
    for o, d, img in eval_views:
        chunks = []
        for i in range(0, o.shape[0], 32768):
            chunks.append(
                render_rays(
                    model, o[i : i + 32768], d[i : i + 32768], aabb_lo, aabb_hi,
                    n_samples=192, occupancy=occupancy, bg_color=bg_color,
                    deterministic=True, n_importance=n_importance,
                )
            )  # fmt: skip
        mse = torch.mean((torch.cat(chunks) - img.reshape(-1, 3)) ** 2)
        total += (-10.0 * torch.log10(mse)).item()
    return total / len(eval_views)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("iterations", nargs="?", type=int, default=3000)
    parser.add_argument("--scene", choices=["real", "real-hd", "lego"], default="real")
    args = parser.parse_args()
    n_iterations = args.iterations

    device = torch.device("mps")
    torch.manual_seed(0)

    cfg, origins, directions, colors, eval_views, aabb_lo, aabb_hi = load_scene(
        args.scene, device
    )

    model = NGPModel(**(cfg.model_kwargs or {})).to(device)
    model.enable_mps_fusion()
    optimizer = torch.optim.Adam(
        [
            {
                "params": model.encoding.parameters(),
                "lr": LR,
                "weight_decay": cfg.hash_weight_decay,
            },
            # full LR for the MLPs too, like instant-ngp (the old /10
            # handicap was never justified by a measurement)
            {"params": model.density_mlp.parameters(), "lr": LR},
            {"params": model.color_mlp.parameters(), "lr": LR},
        ],
        betas=ADAM_BETAS,
        eps=ADAM_EPS,
    )
    lr_lambda = lambda it: LR_FINAL_FRACTION ** (it / n_iterations)  # noqa: E731
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # alpha > 1e-2 over one step's length counts as occupied
    global OCC_SIGMA_THRESHOLD
    step_len = torch.norm(aabb_hi - aabb_lo).item() / N_SAMPLES
    OCC_SIGMA_THRESHOLD = -math.log(1.0 - 1e-2) / step_len
    grid_density = torch.zeros(OCC_RES, OCC_RES, OCC_RES, device=device)
    occupancy = None  # full sampling until OCC_WARMUP

    t0 = time.time()
    for it in range(n_iterations):
        if it >= OCC_WARMUP and (it - OCC_WARMUP) % OCC_UPDATE_EVERY == 0:
            grid_density, occ = bake_occupancy(model, grid_density, device)
            occupancy = occ if occ.float().mean() < OCC_GATE_BELOW else None

        batch_origins, batch_directions, batch_colors = sample_batch(
            origins, directions, colors, BATCH_SIZE
        )
        pred_colors, weight, s = render_rays(
            model,
            batch_origins,
            batch_directions,
            aabb_lo,
            aabb_hi,
            return_extras=True,
            occupancy=occupancy,
            bg_color=cfg.bg_color,
            n_importance=cfg.n_importance,
        )
        photo_loss = torch.mean((pred_colors - batch_colors) ** 2)
        dist_loss = distortion_loss(weight, s)
        # sparsity prior: sigma at uniform random points in the box (any
        # unit direction works, sigma doesn't depend on it)
        rand_pts = torch.rand(BATCH_SIZE, 3, device=origins.device)
        sparsity_loss = model(rand_pts, batch_directions)[0].mean()
        loss = (
            photo_loss
            + cfg.lambda_distortion * dist_loss
            + cfg.lambda_sparsity * sparsity_loss
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        if it % 100 == 0 or it == n_iterations - 1:
            psnr = -10.0 * torch.log10(photo_loss.detach())
            elapsed = time.time() - t0
            eval_str = ""
            if eval_views and (it % 500 == 0 or it == n_iterations - 1):
                eval_str = f"  EVAL psnr={eval_psnr(model, eval_views, aabb_lo, aabb_hi, cfg.bg_color, occupancy, cfg.n_importance):.2f}"
            print(
                f"iter {it:5d}/{n_iterations}  loss={loss.item():.5f}  psnr={psnr.item():.2f}  "
                f"dist={dist_loss.item():.4f}  ({elapsed:.1f}s){eval_str}"
            )

    cfg.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), cfg.checkpoint)
    print(f"saved trained model to {cfg.checkpoint}")


if __name__ == "__main__":
    main()
