"""Hand-fused Metal kernels for the multiresolution hash encoding, the
M1 stand-in for tcnn's fully-fused CUDA grid kernels. torch.compile's
Metal backend already fused the FORWARD well (125->21 ms), but it cannot
fuse the backward: autograd replays it as dozens of eager ops whose
scatter-adds round-trip DRAM (~65 ms, the single biggest cost left).

Here both directions are one hand-written kernel each, launched through
torch.mps.compile_shader directly on MPS tensors (zero-copy, unified
memory). The backward is hand-derived: d(out)/d(table[idx]) is just the
trilinear weight, so each thread atomically adds weight * grad_out into
the 8 corner rows its point touched - exactly tcnn's approach (M1 has
native float atomics). Gradients w.r.t. the input points are never
needed (ray points and the sparsity samples are leaves), so the backward
returns None for them.

Indexing matches model.encode_level exactly: dense row-major while the
level's full grid fits the table, coherent-prime hash after; Metal's
native uint32 arithmetic makes the int32-wrap trick unnecessary.
"""

import torch

PRIME2 = 2654435761
PRIME3 = 805459861

_SOURCE_TEMPLATE = """
#include <metal_stdlib>
using namespace metal;

constant uint N_LEVELS = {n_levels};
constant uint TABLE_SIZE = {table_size};
constant uint F = {features};
constant uint RESOLUTIONS[{n_levels}] = {{ {resolutions} }};

inline uint corner_index(uint3 c, uint resolution) {{
    if (resolution * resolution * resolution <= TABLE_SIZE) {{
        return c.x + c.y * resolution + c.z * resolution * resolution;
    }}
    return (c.x ^ (c.y * {prime2}u) ^ (c.z * {prime3}u)) & (TABLE_SIZE - 1);
}}

kernel void hash_enc_fwd(
    device float* out           [[buffer(0)]],  // (N, N_LEVELS*F)
    device const float* points  [[buffer(1)]],  // (N, 3) in [0,1]
    device const float* tables  [[buffer(2)]],  // (N_LEVELS, TABLE_SIZE, F)
    constant uint& n_points     [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{{
    if (tid >= n_points * N_LEVELS) return;
    uint point = tid % n_points;   // consecutive threads share a level:
    uint level = tid / n_points;   // coalesced point reads, coherent tables
    uint resolution = RESOLUTIONS[level];

    float3 p = float3(points[point * 3], points[point * 3 + 1], points[point * 3 + 2]);
    float3 scaled = p * float(resolution - 1);
    int3 ijk0 = clamp(int3(floor(scaled)), 0, int(resolution) - 2);
    float3 frac = scaled - float3(ijk0);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint corner = 0; corner < 8; corner++) {{
        uint3 d = uint3(corner & 1, (corner >> 1) & 1, (corner >> 2) & 1);
        uint idx = corner_index(uint3(ijk0) + d, resolution);
        float3 w3 = select(1.0f - frac, frac, bool3(d));
        float w = w3.x * w3.y * w3.z;
        device const float* row = tables + (level * TABLE_SIZE + idx) * F;
        acc0 += w * row[0];
        acc1 += w * row[1];
    }}
    out[point * (N_LEVELS * F) + level * F] = acc0;
    out[point * (N_LEVELS * F) + level * F + 1] = acc1;
}}

kernel void hash_enc_bwd(
    device atomic_float* grad_tables [[buffer(0)]],  // zero-init (N_LEVELS, TABLE_SIZE, F)
    device const float* points       [[buffer(1)]],
    device const float* grad_out     [[buffer(2)]],  // (N, N_LEVELS*F)
    constant uint& n_points          [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{{
    if (tid >= n_points * N_LEVELS) return;
    uint point = tid % n_points;
    uint level = tid / n_points;
    uint resolution = RESOLUTIONS[level];

    float3 p = float3(points[point * 3], points[point * 3 + 1], points[point * 3 + 2]);
    float3 scaled = p * float(resolution - 1);
    int3 ijk0 = clamp(int3(floor(scaled)), 0, int(resolution) - 2);
    float3 frac = scaled - float3(ijk0);

    float g0 = grad_out[point * (N_LEVELS * F) + level * F];
    float g1 = grad_out[point * (N_LEVELS * F) + level * F + 1];
    for (uint corner = 0; corner < 8; corner++) {{
        uint3 d = uint3(corner & 1, (corner >> 1) & 1, (corner >> 2) & 1);
        uint idx = corner_index(uint3(ijk0) + d, resolution);
        float3 w3 = select(1.0f - frac, frac, bool3(d));
        float w = w3.x * w3.y * w3.z;
        device atomic_float* row = grad_tables + (level * TABLE_SIZE + idx) * F;
        atomic_fetch_add_explicit(row, w * g0, memory_order_relaxed);
        atomic_fetch_add_explicit(row + 1, w * g1, memory_order_relaxed);
    }}
}}
"""

_lib_cache: dict[tuple, object] = {}


def _get_lib(n_levels: int, table_size: int, features: int, resolutions: list[int]):
    key = (n_levels, table_size, features, tuple(resolutions))
    if key not in _lib_cache:
        _lib_cache[key] = torch.mps.compile_shader(
            _SOURCE_TEMPLATE.format(
                n_levels=n_levels,
                table_size=table_size,
                features=features,
                resolutions=", ".join(f"{r}u" for r in resolutions),
                prime2=PRIME2,
                prime3=PRIME3,
            )
        )
    return _lib_cache[key]


class _FusedHashEncoding(torch.autograd.Function):
    @staticmethod
    def forward(ctx, points, tables, resolutions, table_size):
        n_levels, _, features = tables.shape
        assert features == 2, "kernel accumulates exactly 2 features per level"
        lib = _get_lib(n_levels, table_size, features, resolutions)
        points = points.contiguous()
        n_points = points.shape[0]
        out = torch.empty(
            n_points, n_levels * features, device=points.device, dtype=torch.float32
        )
        lib.hash_enc_fwd(
            out, points, tables.contiguous(), n_points, threads=n_points * n_levels
        )
        ctx.save_for_backward(points)
        ctx.meta = (resolutions, table_size, tables.shape)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        (points,) = ctx.saved_tensors
        resolutions, table_size, tables_shape = ctx.meta
        n_levels, _, features = tables_shape
        lib = _get_lib(n_levels, table_size, features, resolutions)
        n_points = points.shape[0]
        grad_tables = torch.zeros(tables_shape, device=points.device)
        lib.hash_enc_bwd(
            grad_tables,
            points,
            grad_out.contiguous(),
            n_points,
            threads=n_points * n_levels,
        )
        return None, grad_tables, None, None


def fused_hash_encoding(points, tables, resolutions, table_size):
    """Drop-in for HashEncoding.forward's per-level loop: (N,3) points in
    [0,1]^3 -> (N, n_levels*features) fp32, differentiable w.r.t. tables."""
    return _FusedHashEncoding.apply(points, tables, resolutions, table_size)
