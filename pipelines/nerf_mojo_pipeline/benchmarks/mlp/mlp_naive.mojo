"""Phase 3 naive-variant benchmark: full N=1,000,000 rows, three separate
kernel dispatches per forward pass (matching mlp_naive_correctness.mojo),
timed internally (warmup + mean over TIMED_RUNS) to match
bench_numpy.py / bench_torch_mps.py's protocol. The whole 3-dispatch
forward pass is timed as one unit, same as what the numpy/torch baselines
measure.
"""
from std.memory import UnsafePointer
from std.gpu import block_dim, block_idx, thread_idx
from std.gpu.host import DeviceContext
from std.time import perf_counter_ns

comptime dtype = DType.float32

comptime INPUT_DIM = 32
comptime HIDDEN_DIM = 64
comptime OUTPUT_DIM = 4

comptime W1_OFFSET = 0
comptime B1_OFFSET = INPUT_DIM * HIDDEN_DIM
comptime W2_OFFSET = B1_OFFSET + HIDDEN_DIM
comptime B2_OFFSET = W2_OFFSET + HIDDEN_DIM * HIDDEN_DIM
comptime W3_OFFSET = B2_OFFSET + HIDDEN_DIM
comptime B3_OFFSET = W3_OFFSET + HIDDEN_DIM * OUTPUT_DIM
comptime N_WEIGHTS = B3_OFFSET + OUTPUT_DIM

comptime N_ROWS = 1_000_000
comptime THREADS_PER_BLOCK = 250
comptime BLOCKS = N_ROWS // THREADS_PER_BLOCK

comptime WARMUP_RUNS = 2
comptime TIMED_RUNS = 10


def layer1_kernel(
    x: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    weights: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    h1: UnsafePointer[Scalar[dtype], MutAnyOrigin],
):
    var idx = block_idx.x * block_dim.x + thread_idx.x
    for j in range(HIDDEN_DIM):
        var acc = weights[B1_OFFSET + j]
        for k in range(INPUT_DIM):
            acc += x[idx * INPUT_DIM + k] * weights[W1_OFFSET + k * HIDDEN_DIM + j]
        h1[idx * HIDDEN_DIM + j] = acc if acc > 0.0 else Scalar[dtype](0.0)


def layer2_kernel(
    h1: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    weights: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    h2: UnsafePointer[Scalar[dtype], MutAnyOrigin],
):
    var idx = block_idx.x * block_dim.x + thread_idx.x
    for j in range(HIDDEN_DIM):
        var acc = weights[B2_OFFSET + j]
        for k in range(HIDDEN_DIM):
            acc += h1[idx * HIDDEN_DIM + k] * weights[W2_OFFSET + k * HIDDEN_DIM + j]
        h2[idx * HIDDEN_DIM + j] = acc if acc > 0.0 else Scalar[dtype](0.0)


def layer3_kernel(
    h2: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    weights: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    output: UnsafePointer[Scalar[dtype], MutAnyOrigin],
):
    var idx = block_idx.x * block_dim.x + thread_idx.x
    for j in range(OUTPUT_DIM):
        var acc = weights[B3_OFFSET + j]
        for k in range(HIDDEN_DIM):
            acc += h2[idx * HIDDEN_DIM + k] * weights[W3_OFFSET + k * OUTPUT_DIM + j]
        output[idx * OUTPUT_DIM + j] = acc


def main() raises:
    var x_file = open("data/mlp/input.bin", "r")
    var x_bytes = x_file.read_bytes()
    var x_host = x_bytes.unsafe_ptr().bitcast[Scalar[dtype]]()

    var w_file = open("data/mlp/weights.bin", "r")
    var w_bytes = w_file.read_bytes()
    var w_host = w_bytes.unsafe_ptr().bitcast[Scalar[dtype]]()

    with DeviceContext(api="metal") as ctx:
        var x_buf = ctx.enqueue_create_buffer[dtype](N_ROWS * INPUT_DIM)
        var w_buf = ctx.enqueue_create_buffer[dtype](N_WEIGHTS)
        var h1_buf = ctx.enqueue_create_buffer[dtype](N_ROWS * HIDDEN_DIM)
        var h2_buf = ctx.enqueue_create_buffer[dtype](N_ROWS * HIDDEN_DIM)
        var out_buf = ctx.enqueue_create_buffer[dtype](N_ROWS * OUTPUT_DIM)

        with x_buf.map_to_host() as x_h:
            for i in range(N_ROWS * INPUT_DIM):
                x_h[i] = x_host[i]
        with w_buf.map_to_host() as w_h:
            for i in range(N_WEIGHTS):
                w_h[i] = w_host[i]

        for _ in range(WARMUP_RUNS):
            ctx.enqueue_function[layer1_kernel](
                x_buf, w_buf, h1_buf, grid_dim=BLOCKS, block_dim=THREADS_PER_BLOCK,
            )
            ctx.enqueue_function[layer2_kernel](
                h1_buf, w_buf, h2_buf, grid_dim=BLOCKS, block_dim=THREADS_PER_BLOCK,
            )
            ctx.enqueue_function[layer3_kernel](
                h2_buf, w_buf, out_buf, grid_dim=BLOCKS, block_dim=THREADS_PER_BLOCK,
            )
        ctx.synchronize()

        var total_ns: Int = 0
        for _ in range(TIMED_RUNS):
            var t0 = perf_counter_ns()
            ctx.enqueue_function[layer1_kernel](
                x_buf, w_buf, h1_buf, grid_dim=BLOCKS, block_dim=THREADS_PER_BLOCK,
            )
            ctx.enqueue_function[layer2_kernel](
                h1_buf, w_buf, h2_buf, grid_dim=BLOCKS, block_dim=THREADS_PER_BLOCK,
            )
            ctx.enqueue_function[layer3_kernel](
                h2_buf, w_buf, out_buf, grid_dim=BLOCKS, block_dim=THREADS_PER_BLOCK,
            )
            ctx.synchronize()
            var t1 = perf_counter_ns()
            total_ns += t1 - t0

        var mean_s = Float64(total_ns) / Float64(TIMED_RUNS) / 1.0e9
        print("MEAN_TIME_S", mean_s)
