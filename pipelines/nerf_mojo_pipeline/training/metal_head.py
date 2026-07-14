"""Hand-fused Metal kernels for the network head: SH basis + density MLP
(32->64->16) + trunc-exp + color MLP (32->64->64->3) + sigmoid, forward
and backward - the M1 counterpart of tcnn's fully-fused MLP, adapted to
what an M1 without tensor cores is good at.

Eager MPS evaluates the head as ~15 separate kernels (matmul, bias, relu,
cat, sigmoid, exp, ...), each writing its whole (N, 64) fp32 intermediate
to DRAM and reading it back - bandwidth-bound at 196k points. The fused
design here:

* one Metal kernel PER LAYER, with the bias + activation (+ trunc-exp
  sigma, + writing straight into the [sh|g] color-input buffer - the
  eager path's `cat`) folded into the matmul epilogue, so every layer is
  exactly one DRAM read + one DRAM write. A single whole-head mega-kernel
  was tried first and was SLOWER than eager: ~230 floats of per-thread
  activation arrays spill out of registers into device memory (tcnn
  avoids this with warp-cooperative tensor-core tiles, which M1 lacks).
  Per-layer, a thread carries only its <=64-float input row.
* the backward delta chain is the same trick with the transposed weights,
  the relu mask fused in (d_in = (W^T d_out) * (a > 0), hand-derived);
  g's delta gets BOTH contributions - the color-input path and the
  trunc-exp sigma path (exp(clamp(g0-1, max 15)), instant-ngp's clamp).
* weight/bias gradients are five plain torch.mm / sum(0) calls over the
  saved activations (activations^T @ deltas): MPS's hand-tuned matmuls
  beat anything hand-rolled for those big reductions.

Gradients w.r.t. directions are never needed (rays are leaves); the
gradient w.r.t. the encoding features is d1 @ W1 (one more torch.mm).
"""

import torch

HIDDEN = 64
FEAT = 32  # encoding output = density-net input
GEO = 16  # density-net output (sigma logit + 15 geo features)
CIN = 32  # color-net input = SH(16) + GEO(16)

_HEADER = """
#include <metal_stdlib>
using namespace metal;

inline void sh_basis(float3 d, thread float* out) {
    float x = d.x, y = d.y, z = d.z;
    float xy = x * y, xz = x * z, yz = y * z;
    float x2 = x * x, y2 = y * y, z2 = z * z;
    out[0] = 0.28209479177387814f;
    out[1] = -0.48860251190291987f * y;
    out[2] = 0.48860251190291987f * z;
    out[3] = -0.48860251190291987f * x;
    out[4] = 1.0925484305920792f * xy;
    out[5] = -1.0925484305920792f * yz;
    out[6] = 0.94617469575755997f * z2 - 0.31539156525251999f;
    out[7] = -1.0925484305920792f * xz;
    out[8] = 0.54627421529603959f * x2 - 0.54627421529603959f * y2;
    out[9] = 0.59004358992664352f * y * (-3.0f * x2 + y2);
    out[10] = 2.8906114426405538f * xy * z;
    out[11] = 0.45704579946446572f * y * (1.0f - 5.0f * z2);
    out[12] = 0.3731763325901154f * z * (5.0f * z2 - 3.0f);
    out[13] = 0.45704579946446572f * x * (1.0f - 5.0f * z2);
    out[14] = 1.4453057213202769f * z * (x2 - y2);
    out[15] = 0.59004358992664352f * x * (-x2 + 3.0f * y2);
}

kernel void sh_fill(
    device float* cin        [[buffer(0)]],  // (N, 32), sh -> cols 0..15
    device const float* dirs [[buffer(1)]],  // (N, 3)
    constant uint& n         [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= n) return;
    float sh[16];
    sh_basis(float3(dirs[tid * 3], dirs[tid * 3 + 1], dirs[tid * 3 + 2]), sh);
    for (uint j = 0; j < 16; j++) cin[tid * 32 + j] = sh[j];
}
"""

# forward layer: out[j] = act(b[j] + sum_i x[i] * W[j*IN+i])
# nn.Linear layout: W is (out, in). ACT: 0 none, 1 relu, 2 sigmoid.
_FWD_LAYER = """
kernel void fwd_{name}(
    device float* out        [[buffer(0)]],
    device const float* x    [[buffer(1)]],
    device const float* W    [[buffer(2)]],
    device const float* b    [[buffer(3)]],
    {sigma_arg}
    constant uint& n         [[buffer({n_buf})]],
    uint tid [[thread_position_in_grid]])
{{
    if (tid >= n) return;
    float xr[{IN}];
    for (uint i = 0; i < {IN}; i++) xr[i] = x[tid * {in_stride} + {in_offset} + i];
    for (uint j = 0; j < {OUT}; j++) {{
        float acc = b[j];
        for (uint i = 0; i < {IN}; i++) acc += xr[i] * W[j * {IN} + i];
        {act}
        out[tid * {out_stride} + {out_offset} + j] = acc;
        {sigma_write}
    }}
}}
"""

# backward layer: d_in[i] = (sum_j W[j*IN+i] * d_out[j]) * relu'(a_in[i])
_BWD_LAYER = """
kernel void bwd_{name}(
    device float* d_in         [[buffer(0)]],
    device const float* d_out  [[buffer(1)]],
    device const float* W      [[buffer(2)]],
    device const float* a_in   [[buffer(3)]],
    constant uint& n           [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{{
    if (tid >= n) return;
    float dr[{OUT}];
    for (uint j = 0; j < {OUT}; j++) dr[j] = d_out[tid * {out_stride} + {out_offset} + j];
    for (uint i = 0; i < {IN}; i++) {{
        float acc = 0.0f;
        for (uint j = 0; j < {OUT}; j++) acc += W[j * {IN} + i] * dr[j];
        {mask}
        d_in[tid * {IN} + i] = acc;
    }}
}}
"""

# g's delta: color-input path (cols 16..31 of W3) + trunc-exp sigma path,
# then rgb's pre-sigmoid delta as the same kernel family can't fuse it.
_BWD_SPECIAL = """
kernel void bwd_dg(
    device float* dg                [[buffer(0)]],  // (N, 16)
    device const float* d2          [[buffer(1)]],  // (N, 64)
    device const float* W3          [[buffer(2)]],  // (64, 32)
    device const float* cin         [[buffer(3)]],  // (N, 32), g0 at col 16
    device const float* grad_sigma  [[buffer(4)]],  // (N,)
    constant uint& n                [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{{
    if (tid >= n) return;
    float dr[64];
    for (uint j = 0; j < 64; j++) dr[j] = d2[tid * 64 + j];
    for (uint i = 0; i < 16; i++) {{
        float acc = 0.0f;
        for (uint j = 0; j < 64; j++) acc += W3[j * 32 + 16 + i] * dr[j];
        if (i == 0) {{
            float g0m1 = cin[tid * 32 + 16] - 1.0f;
            acc += grad_sigma[tid] * exp(min(g0m1, 15.0f));
        }}
        dg[tid * 16 + i] = acc;
    }}
}}

kernel void bwd_dz5(
    device float* dz5              [[buffer(0)]],  // (N, 3)
    device const float* grad_rgb   [[buffer(1)]],
    device const float* rgb        [[buffer(2)]],
    constant uint& n               [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{{
    if (tid >= n) return;
    for (uint j = 0; j < 3; j++) {{
        float r = rgb[tid * 3 + j];
        dz5[tid * 3 + j] = grad_rgb[tid * 3 + j] * r * (1.0f - r);
    }}
}}
"""


def _build_source() -> str:
    def fwd(name, IN, OUT, act, in_stride=None, in_offset=0, out_stride=None,
            out_offset=0, sigma=False):  # fmt: skip
        acts = {
            0: "",
            1: "acc = max(acc, 0.0f);",
            2: "acc = 1.0f / (1.0f + exp(-acc));",
        }
        return _FWD_LAYER.format(
            name=name, IN=IN, OUT=OUT, act=acts[act],
            in_stride=in_stride or IN, in_offset=in_offset,
            out_stride=out_stride or OUT, out_offset=out_offset,
            sigma_arg="device float* sigma [[buffer(4)]]," if sigma else "",
            n_buf=5 if sigma else 4,
            sigma_write="if (j == 0) sigma[tid] = exp(acc - 1.0f);" if sigma else "",
        )  # fmt: skip

    def bwd(name, IN, OUT, masked, out_stride=None, out_offset=0):
        return _BWD_LAYER.format(
            name=name, IN=IN, OUT=OUT,
            out_stride=out_stride or OUT, out_offset=out_offset,
            mask="acc = a_in[tid * {IN} + i] > 0.0f ? acc : 0.0f;".format(IN=IN)
            if masked else "",
        )  # fmt: skip

    return (
        _HEADER
        # density: feat -> a1 -> g (g written into cin cols 16..31, sigma fused)
        + fwd("l1", FEAT, HIDDEN, act=1)
        + fwd("l2", HIDDEN, GEO, act=0, out_stride=CIN, out_offset=16, sigma=True)
        # color: cin -> a2 -> a3 -> rgb (sigmoid fused)
        + fwd("l3", CIN, HIDDEN, act=1)
        + fwd("l4", HIDDEN, HIDDEN, act=1)
        + fwd("l5", HIDDEN, 3, act=2)
        # deltas: dz5 -> d3 -> d2 -> dg -> d1
        + bwd("d3", HIDDEN, 3, masked=True)
        + bwd("d2", HIDDEN, HIDDEN, masked=True)
        + bwd("d1", HIDDEN, GEO, masked=True)
        + _BWD_SPECIAL
    )


_lib = None


def _get_lib():
    global _lib
    if _lib is None:
        _lib = torch.mps.compile_shader(_build_source())
    return _lib


class _FusedHead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, feat, dirs, W1, b1, W2, b2, W3, b3, W4, b4, W5, b5):
        lib = _get_lib()
        n = feat.shape[0]
        dev = feat.device
        feat = feat.contiguous()
        a1 = torch.empty(n, HIDDEN, device=dev)
        cin = torch.empty(n, CIN, device=dev)
        a2 = torch.empty(n, HIDDEN, device=dev)
        a3 = torch.empty(n, HIDDEN, device=dev)
        sigma = torch.empty(n, device=dev)
        rgb = torch.empty(n, 3, device=dev)
        lib.sh_fill(cin, dirs.contiguous(), n, threads=n)
        lib.fwd_l1(a1, feat, W1, b1, n, threads=n)
        lib.fwd_l2(cin, a1, W2, b2, sigma, n, threads=n)
        lib.fwd_l3(a2, cin, W3, b3, n, threads=n)
        lib.fwd_l4(a3, a2, W4, b4, n, threads=n)
        lib.fwd_l5(rgb, a3, W5, b5, n, threads=n)
        ctx.save_for_backward(feat, a1, cin, a2, a3, rgb, W1, W2, W3, W4, W5)
        return sigma, rgb

    @staticmethod
    def backward(ctx, grad_sigma, grad_rgb):
        feat, a1, cin, a2, a3, rgb, W1, W2, W3, W4, W5 = ctx.saved_tensors
        lib = _get_lib()
        n = feat.shape[0]
        dev = feat.device
        dz5 = torch.empty(n, 3, device=dev)
        d3 = torch.empty(n, HIDDEN, device=dev)
        d2 = torch.empty(n, HIDDEN, device=dev)
        dg = torch.empty(n, GEO, device=dev)
        d1 = torch.empty(n, HIDDEN, device=dev)
        lib.bwd_dz5(dz5, grad_rgb.contiguous(), rgb, n, threads=n)
        lib.bwd_d3(d3, dz5, W5, a3, n, threads=n)
        lib.bwd_d2(d2, d3, W4, a2, n, threads=n)
        lib.bwd_dg(dg, d2, W3, cin, grad_sigma.contiguous(), n, threads=n)
        lib.bwd_d1(d1, dg, W2, a1, n, threads=n)
        # weight/bias grads: MPS's tuned matmuls own these big reductions
        return (
            d1 @ W1,  # grad w.r.t. feat -> flows into the hash encoding
            None,  # dirs
            d1.t() @ feat, d1.sum(0),
            dg.t() @ a1, dg.sum(0),
            d2.t() @ cin, d2.sum(0),
            d3.t() @ a2, d3.sum(0),
            dz5.t() @ a3, dz5.sum(0),
        )  # fmt: skip


def fused_head(feat, dirs, density_mlp, color_mlp):
    """Fused SH + density MLP + trunc_exp + color MLP + sigmoid.
    Returns (sigma (N,), rgb (N,3)); differentiable w.r.t. feat and all
    MLP weights."""
    return _FusedHead.apply(
        feat, dirs,
        density_mlp[0].weight, density_mlp[0].bias,
        density_mlp[2].weight, density_mlp[2].bias,
        color_mlp[0].weight, color_mlp[0].bias,
        color_mlp[2].weight, color_mlp[2].bias,
        color_mlp[4].weight, color_mlp[4].bias,
    )  # fmt: skip
