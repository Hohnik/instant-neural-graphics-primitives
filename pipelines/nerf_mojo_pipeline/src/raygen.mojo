"""Phase 1 benchmark: full 1024x1024 grid (1,048,576 rays), timed internally
(warmup + mean over TIMED_RUNS) to match the timing protocol used by
bench_numpy.py / bench_torch_mps.py (mean wall-clock of the compute call
itself, GPU/JIT warmup excluded). Correctness is checked separately, on a
small grid, by raygen_correctness.mojo / check_correctness.py.
"""
from std.memory import UnsafePointer
from std.gpu import block_dim, block_idx, thread_idx
from std.gpu.host import DeviceContext
from std.math import sqrt
from std.time import perf_counter_ns

comptime WIDTH = 1024
comptime HEIGHT = 1024
comptime N_RAYS = WIDTH * HEIGHT
comptime THREADS_PER_BLOCK = 256
comptime BLOCKS = N_RAYS // THREADS_PER_BLOCK

comptime FX = Float32(800.0)
comptime FY = Float32(800.0)
comptime CX = Float32(512.0)
comptime CY = Float32(512.0)

comptime R00 = Float32(0.9553364891256061)
comptime R02 = Float32(0.29552020666133955)
comptime R20 = Float32(-0.29552020666133955)
comptime R22 = Float32(0.9553364891256061)
comptime T0 = Float32(0.1)
comptime T1 = Float32(0.2)
comptime T2 = Float32(5.0)

comptime dtype = DType.float32

comptime WARMUP_RUNS = 2
comptime TIMED_RUNS = 10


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

        for _ in range(WARMUP_RUNS):
            ctx.enqueue_function[raygen_kernel](
                ox, oy, oz, dx, dy, dz,
                grid_dim=BLOCKS,
                block_dim=THREADS_PER_BLOCK,
            )
        ctx.synchronize()

        var total_ns: Int = 0
        for _ in range(TIMED_RUNS):
            var t0 = perf_counter_ns()
            ctx.enqueue_function[raygen_kernel](
                ox, oy, oz, dx, dy, dz,
                grid_dim=BLOCKS,
                block_dim=THREADS_PER_BLOCK,
            )
            ctx.synchronize()
            var t1 = perf_counter_ns()
            total_ns += t1 - t0

        var mean_s = Float64(total_ns) / Float64(TIMED_RUNS) / 1.0e9
        print("MEAN_TIME_S", mean_s)
