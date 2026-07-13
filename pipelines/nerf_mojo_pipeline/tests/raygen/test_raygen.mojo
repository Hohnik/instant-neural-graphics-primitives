"""Phase 1 correctness check: small grid (8x8 = 64 rays), same camera
intrinsics/pose as bench_raygen.mojo (full 1024x1024 grid) and common.py.
Prints one line per ray as 6 space-separated floats: "ox oy oz dx dy dz".
Compared against common.generate_rays_numpy(width=8, height=8) by
check_correctness.py - NOT against the full 1024x1024 expected.npz.
"""
from std.memory import UnsafePointer
from std.gpu import block_dim, block_idx, thread_idx
from std.gpu.host import DeviceContext
from std.math import sqrt

comptime WIDTH = 8
comptime HEIGHT = 8
comptime N_RAYS = WIDTH * HEIGHT
comptime FX = Float32(800.0)
comptime FY = Float32(800.0)
comptime CX = Float32(512.0)
comptime CY = Float32(512.0)

# R_C2W = rotation by theta=0.3 rad about Y axis; T_C2W = (0.1, 0.2, 5.0)
comptime R00 = Float32(0.9553364891256061)
comptime R02 = Float32(0.29552020666133955)
comptime R20 = Float32(-0.29552020666133955)
comptime R22 = Float32(0.9553364891256061)
comptime T0 = Float32(0.1)
comptime T1 = Float32(0.2)
comptime T2 = Float32(5.0)

comptime dtype = DType.float32


def raygen_kernel(
    ox: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    oy: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    oz: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    dx: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    dy: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    dz: UnsafePointer[Scalar[dtype], MutAnyOrigin],
):
    var idx = block_idx.x * block_dim.x + thread_idx.x
    var px = idx % WIDTH
    var py = idx // WIDTH

    var dcx = (Scalar[dtype](px) - CX) / FX
    var dcy = -(Scalar[dtype](py) - CY) / FY
    var dcz = Scalar[dtype](-1.0)

    var wx = R00 * dcx + R02 * dcz
    var wy = dcy
    var wz = R20 * dcx + R22 * dcz

    var norm = sqrt(wx * wx + wy * wy + wz * wz)
    wx /= norm
    wy /= norm
    wz /= norm

    ox[idx] = T0
    oy[idx] = T1
    oz[idx] = T2
    dx[idx] = wx
    dy[idx] = wy
    dz[idx] = wz


def main() raises:
    with DeviceContext(api="metal") as ctx:
        var ox = ctx.enqueue_create_buffer[dtype](N_RAYS)
        var oy = ctx.enqueue_create_buffer[dtype](N_RAYS)
        var oz = ctx.enqueue_create_buffer[dtype](N_RAYS)
        var dx = ctx.enqueue_create_buffer[dtype](N_RAYS)
        var dy = ctx.enqueue_create_buffer[dtype](N_RAYS)
        var dz = ctx.enqueue_create_buffer[dtype](N_RAYS)

        ctx.enqueue_function[raygen_kernel](
            ox, oy, oz, dx, dy, dz,
            grid_dim=1,
            block_dim=N_RAYS,
        )
        ctx.synchronize()

        with ox.map_to_host() as ox_h, oy.map_to_host() as oy_h, oz.map_to_host() as oz_h, \
             dx.map_to_host() as dx_h, dy.map_to_host() as dy_h, dz.map_to_host() as dz_h:
            for i in range(N_RAYS):
                print(
                    ox_h[i], oy_h[i], oz_h[i],
                    dx_h[i], dy_h[i], dz_h[i],
                )
