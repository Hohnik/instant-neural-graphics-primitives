"""Phase 4 benchmark: full N=100,000 rays x 128 samples, timed internally
(warmup + mean over TIMED_RUNS) to match bench_numpy.py / bench_torch_mps.py's
protocol. One thread per ray (100 threads/group, matching the Phase 2/3
threadgroup-sizing lesson), sequential loop with early termination.
"""
from std.memory import UnsafePointer
from std.gpu import block_dim, block_idx, thread_idx
from std.gpu.host import DeviceContext
from std.math import exp
from std.time import perf_counter_ns

comptime dtype = DType.float32

comptime SAMPLES_PER_RAY = 128
comptime DELTA = Float32(1.0) / Float32(SAMPLES_PER_RAY)
comptime EPSILON = Float32(1e-4)

comptime N_RAYS = 100_000
comptime THREADS_PER_GROUP = 100
comptime GROUPS = N_RAYS // THREADS_PER_GROUP

comptime WARMUP_RUNS = 2
comptime TIMED_RUNS = 10


def composite_kernel(
    sigma: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    rgb: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    output: UnsafePointer[Scalar[dtype], MutAnyOrigin],
):
    var idx = block_idx.x * block_dim.x + thread_idx.x
    var base = idx * SAMPLES_PER_RAY

    var T: Scalar[dtype] = 1.0
    var color_r: Scalar[dtype] = 0.0
    var color_g: Scalar[dtype] = 0.0
    var color_b: Scalar[dtype] = 0.0

    for s in range(SAMPLES_PER_RAY):
        if T < EPSILON:
            break
        var sig = sigma[base + s]
        var alpha = Scalar[dtype](1.0) - exp(-sig * DELTA)
        var weight = T * alpha
        var rgb_base = (base + s) * 3
        color_r += weight * rgb[rgb_base + 0]
        color_g += weight * rgb[rgb_base + 1]
        color_b += weight * rgb[rgb_base + 2]
        T *= Scalar[dtype](1.0) - alpha

    output[idx * 3 + 0] = color_r
    output[idx * 3 + 1] = color_g
    output[idx * 3 + 2] = color_b


def main() raises:
    var sigma_file = open("data/composite/sigma.bin", "r")
    var sigma_bytes = sigma_file.read_bytes()
    var sigma_host = sigma_bytes.unsafe_ptr().bitcast[Scalar[dtype]]()

    var rgb_file = open("data/composite/rgb.bin", "r")
    var rgb_bytes = rgb_file.read_bytes()
    var rgb_host = rgb_bytes.unsafe_ptr().bitcast[Scalar[dtype]]()

    with DeviceContext(api="metal") as ctx:
        var sigma_buf = ctx.enqueue_create_buffer[dtype](N_RAYS * SAMPLES_PER_RAY)
        var rgb_buf = ctx.enqueue_create_buffer[dtype](N_RAYS * SAMPLES_PER_RAY * 3)
        var out_buf = ctx.enqueue_create_buffer[dtype](N_RAYS * 3)

        with sigma_buf.map_to_host() as sigma_h:
            for i in range(N_RAYS * SAMPLES_PER_RAY):
                sigma_h[i] = sigma_host[i]
        with rgb_buf.map_to_host() as rgb_h:
            for i in range(N_RAYS * SAMPLES_PER_RAY * 3):
                rgb_h[i] = rgb_host[i]

        for _ in range(WARMUP_RUNS):
            ctx.enqueue_function[composite_kernel](
                sigma_buf, rgb_buf, out_buf, grid_dim=GROUPS, block_dim=THREADS_PER_GROUP,
            )
        ctx.synchronize()

        var total_ns: Int = 0
        for _ in range(TIMED_RUNS):
            var t0 = perf_counter_ns()
            ctx.enqueue_function[composite_kernel](
                sigma_buf, rgb_buf, out_buf, grid_dim=GROUPS, block_dim=THREADS_PER_GROUP,
            )
            ctx.synchronize()
            var t1 = perf_counter_ns()
            total_ns += t1 - t0

        var mean_s = Float64(total_ns) / Float64(TIMED_RUNS) / 1.0e9
        print("MEAN_TIME_S", mean_s)
