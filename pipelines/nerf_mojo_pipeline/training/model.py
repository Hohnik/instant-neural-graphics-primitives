"""Our own instant-ngp-style model: multiresolution hash encoding + tiny
MLPs, trained with plain PyTorch autograd (MPS backend) instead of relying
on nerfstudio/tinycudann/CUDA. We control the entire weight layout, so
there's nothing to reverse-engineer on the Mojo inference side (the earlier
tcnn-checkpoint-extraction approach failed on tcnn's opaque parameter
packing).

Matches instant-ngp/tcnn where it matters: coherent-prime hash, dense
(collision-free) indexing for levels whose full grid fits the table,
truncated-exp density activation, all 16 density-net outputs fed to the
color net. Deliberate simplifications vs. the original paper / nerfstudio
(YAGNI - each adds real complexity for a benefit that doesn't matter for
a small, single, static, object-centric capture):
- every level uses the SAME table allocation (the memory "waste" for small
  dense coarse levels is negligible at these table sizes).
- no tcnn-style 0.5 stagger offset in the position scaling - a numerical
  detail for avoiding grid-alignment artifacts, not required for
  correctness.
- no appearance embedding - a single static scene doesn't need
  per-training-image latent codes.
- no scene contraction - a plain bounded scene box (like the original
  instant-ngp paper's synthetic/object-centric mode), not nerfstudio's
  MipNeRF-360-style unbounded-background contraction.
"""

import math

import torch
import torch.nn as nn

PRIME2 = 2654435761
PRIME3 = 805459861
# int32 two's-complement wrap of PRIME2 (M1 GPUs have no native int64;
# int32 multiply/xor wrap to the same low 32 bits as uint32 arithmetic,
# and the table size is a power of two so the final mask only keeps low
# bits - the result is bit-identical to the uint32 hash)
PRIME2_I32 = PRIME2 - (1 << 32)


class trunc_exp(torch.autograd.Function):
    """instant-ngp's density activation: exp forward, gradient clamped in
    the backward pass so early large densities can't blow up training."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return torch.exp(x)

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        return grad * torch.exp(x.clamp(max=15.0))


def encode_level(
    points: torch.Tensor, table: torch.Tensor, resolution: int, table_size: int
) -> torch.Tensor:
    """One hash-grid level: trilinear interpolation of 8 table entries per
    point. A standalone function (not a method over all 16 levels) so
    torch.compile can fuse it into a couple of Metal kernels per level -
    compiling the whole 16-level encoding at once generates fused kernels
    that exceed Metal's per-kernel buffer limit and fail to compile."""
    scaled = points * (resolution - 1)
    ijk0 = torch.floor(scaled).int().clamp(0, resolution - 2)
    frac = scaled - ijk0.float()

    acc = torch.zeros(points.shape[0], table.shape[-1], device=points.device)
    for corner in range(8):
        dx, dy, dz = corner & 1, (corner >> 1) & 1, (corner >> 2) & 1
        ci = ijk0[:, 0] + dx
        cj = ijk0[:, 1] + dy
        ck = ijk0[:, 2] + dz

        # tcnn's grid_index: dense (collision-free) row-major indexing
        # while the level's full grid fits the table, the coherent-prime
        # hash instant-ngp/tcnn uses once it doesn't
        if resolution**3 <= table_size:
            idx = ci + cj * resolution + ck * (resolution * resolution)
        else:
            idx = (ci ^ (cj * PRIME2_I32) ^ (ck * PRIME3)) & (table_size - 1)

        wx = frac[:, 0] if dx == 1 else (1.0 - frac[:, 0])
        wy = frac[:, 1] if dy == 1 else (1.0 - frac[:, 1])
        wz = frac[:, 2] if dz == 1 else (1.0 - frac[:, 2])
        weight = (wx * wy * wz).unsqueeze(-1)

        acc = acc + weight * table[idx.long()]
    return acc


class HashEncoding(nn.Module):
    def __init__(
        self,
        n_levels: int = 16,
        log2_hashmap_size: int = 17,
        features_per_level: int = 2,
        base_resolution: int = 16,
        # 256, not the paper's 1024+: the finest level should resolve the
        # object at training-image scale (200px wide views), not give a
        # 17-photo capture room to memorize per-view detail. Levels finer
        # than the photos can constrain only overfit.
        max_resolution: int = 256,
    ):
        super().__init__()
        self.n_levels = n_levels
        self.table_size = 2**log2_hashmap_size
        self.features_per_level = features_per_level
        self.base_resolution = base_resolution

        growth_factor = math.exp(
            (math.log(max_resolution) - math.log(base_resolution)) / (n_levels - 1)
        )
        self.resolutions = [
            round(base_resolution * growth_factor**level) for level in range(n_levels)
        ]

        # (n_levels, table_size, features_per_level) - one flat parameter,
        # small init scale matching instant-ngp's convention.
        self.tables = nn.Parameter(
            torch.empty(n_levels, self.table_size, features_per_level).uniform_(
                -1e-4, 1e-4
            )
        )

        # swapped for the fused Metal kernels by NGPModel.enable_mps_fusion()
        self.level_fn = encode_level
        self.use_metal_kernel = False

    def get_out_dim(self) -> int:
        return self.n_levels * self.features_per_level

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        """points: (N, 3) in [0, 1]^3. Returns (N, n_levels * features_per_level)."""
        if self.use_metal_kernel:
            from metal_encoding import fused_hash_encoding

            return fused_hash_encoding(
                points, self.tables, self.resolutions, self.table_size
            )
        return torch.cat(
            [
                self.level_fn(points, self.tables[level], resolution, self.table_size)
                for level, resolution in enumerate(self.resolutions)
            ],
            dim=-1,
        )


def sh_encode_degree4(d: torch.Tensor) -> torch.Tensor:
    """d: (N,3) unit direction vectors. Returns (N,16) SH basis values
    (degree-4 real spherical harmonics, same closed-form used by
    instant-ngp/tcnn - a fixed, parameter-free basis, not something that
    benefits from being "our own")."""
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    xy, xz, yz = x * y, x * z, y * z
    x2, y2, z2 = x * x, y * y, z * z
    out = torch.empty(d.shape[0], 16, device=d.device, dtype=d.dtype)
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


class NGPModel(nn.Module):
    def __init__(
        self,
        n_levels: int = 16,
        log2_hashmap_size: int = 17,
        features_per_level: int = 2,
        base_resolution: int = 16,
        max_resolution: int = 256,  # see HashEncoding for why not 1024
        geo_feat_dim: int = 15,
        hidden_dim: int = 64,
    ):
        super().__init__()
        self.geo_feat_dim = geo_feat_dim

        self.encoding = HashEncoding(
            n_levels=n_levels,
            log2_hashmap_size=log2_hashmap_size,
            features_per_level=features_per_level,
            base_resolution=base_resolution,
            max_resolution=max_resolution,
        )

        density_in = self.encoding.get_out_dim()
        self.density_mlp = nn.Sequential(
            nn.Linear(density_in, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1 + geo_feat_dim),
        )

        # SH(16) + the FULL density-net output (16, density logit included),
        # exactly like instant-ngp; no appearance embedding
        color_in = 16 + 1 + geo_feat_dim
        self.color_mlp = nn.Sequential(
            nn.Linear(color_in, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 3),
        )

        # swapped for the fused Metal path by enable_mps_fusion()
        self.sh_fn = sh_encode_degree4
        self.use_metal_head = False

    def forward(self, points: torch.Tensor, directions: torch.Tensor):
        """points, directions: (N,3), points already normalized to [0,1]^3.
        Returns (sigma (N,), rgb (N,3))."""
        feat = self.encoding(points)
        if self.use_metal_head:
            from metal_head import fused_head

            return fused_head(feat, directions, self.density_mlp, self.color_mlp)
        h = self.density_mlp(feat)
        density_raw = h[:, 0]
        sigma = trunc_exp.apply(
            density_raw - 1.0
        )  # -1 bias: start close to empty, like instant-ngp's init trick

        sh = self.sh_fn(directions)
        color_in = torch.cat([sh, h], dim=-1)
        rgb = torch.sigmoid(self.color_mlp(color_in))
        return sigma, rgb

    def enable_mps_fusion(self):
        """Swap in the fused GPU paths - the M1 equivalent of tcnn's
        fully-fused CUDA kernels. The hash encoding (both directions) uses
        hand-written Metal kernels via torch.mps.compile_shader (see
        metal_encoding.py): torch.compile could fuse only the forward
        (125->21 ms), while autograd's replayed backward stayed the
        biggest cost; the hand-derived kernel pair takes both well under
        eager's forward alone. The SH basis stays on torch.compile's
        Metal backend (5.9->0.3 ms). The nn.Linear layers deliberately
        stay eager: inductor's generated Metal matmuls are ~2x SLOWER
        than MPS's hand-tuned ones. Opt-in from train.py because these
        paths are MPS-only (export runs on CPU tensors)."""
        self.encoding.use_metal_kernel = True
        self.use_metal_head = True
