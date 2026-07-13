"""Phase 3 fused-variant benchmark: full N=1,000,000 rows, single kernel
dispatch per forward pass (weights loaded into threadgroup memory once per
group, reused across a ROWS_PER_THREAD=10 row-chunk per thread, no
intermediate global-memory writes between layers), timed internally
(warmup + mean over TIMED_RUNS) to match bench_numpy.py's protocol.
"""
from std.memory import UnsafePointer
from std.gpu import barrier, block_dim, block_idx, thread_idx
from std.gpu.host import DeviceContext
from std.gpu.memory import AddressSpace
from std.time import perf_counter_ns
from layout.tile_layout import row_major
from layout.tile_tensor import stack_allocation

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

comptime THREADS_PER_GROUP = 100
comptime ROWS_PER_THREAD = 10
comptime ROWS_PER_GROUP = THREADS_PER_GROUP * ROWS_PER_THREAD

comptime N_ROWS = 1_000_000
comptime GROUPS = N_ROWS // ROWS_PER_GROUP

comptime WARMUP_RUNS = 2
comptime TIMED_RUNS = 10


def mlp_fused_kernel(
    x: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    weights: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    output: UnsafePointer[Scalar[dtype], MutAnyOrigin],
):
    var w_shared = stack_allocation[
        dtype=dtype, address_space=AddressSpace.SHARED
    ](row_major[1, N_WEIGHTS]())

    var tid = thread_idx.x
    var i = tid
    while i < N_WEIGHTS:
        w_shared[0, i] = weights[i]
        i += THREADS_PER_GROUP
    barrier()

    var group_base = block_idx.x * ROWS_PER_GROUP
    var row_start = group_base + tid * ROWS_PER_THREAD

    for r in range(ROWS_PER_THREAD):
        var row = row_start + r

        var h1 = InlineArray[Scalar[dtype], HIDDEN_DIM](fill=0)
        for j in range(HIDDEN_DIM):
            var acc = w_shared[0, B1_OFFSET + j]
            for k in range(INPUT_DIM):
                acc += x[row * INPUT_DIM + k] * w_shared[0, W1_OFFSET + k * HIDDEN_DIM + j]
            h1[j] = acc if acc > 0.0 else Scalar[dtype](0.0)

        var h2 = InlineArray[Scalar[dtype], HIDDEN_DIM](fill=0)
        for j in range(HIDDEN_DIM):
            var acc = w_shared[0, B2_OFFSET + j]
            for k in range(HIDDEN_DIM):
                acc += h1[k] * w_shared[0, W2_OFFSET + k * HIDDEN_DIM + j]
            h2[j] = acc if acc > 0.0 else Scalar[dtype](0.0)

        for j in range(OUTPUT_DIM):
            var acc = w_shared[0, B3_OFFSET + j]
            for k in range(HIDDEN_DIM):
                acc += h2[k] * w_shared[0, W3_OFFSET + k * OUTPUT_DIM + j]
            output[row * OUTPUT_DIM + j] = acc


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
        var out_buf = ctx.enqueue_create_buffer[dtype](N_ROWS * OUTPUT_DIM)

        with x_buf.map_to_host() as x_h:
            for i in range(N_ROWS * INPUT_DIM):
                x_h[i] = x_host[i]
        with w_buf.map_to_host() as w_h:
            for i in range(N_WEIGHTS):
                w_h[i] = w_host[i]

        for _ in range(WARMUP_RUNS):
            ctx.enqueue_function[mlp_fused_kernel](
                x_buf, w_buf, out_buf, grid_dim=GROUPS, block_dim=THREADS_PER_GROUP,
            )
        ctx.synchronize()

        var total_ns: Int = 0
        for _ in range(TIMED_RUNS):
            var t0 = perf_counter_ns()
            ctx.enqueue_function[mlp_fused_kernel](
                x_buf, w_buf, out_buf, grid_dim=GROUPS, block_dim=THREADS_PER_GROUP,
            )
            ctx.synchronize()
            var t1 = perf_counter_ns()
            total_ns += t1 - t0

        var mean_s = Float64(total_ns) / Float64(TIMED_RUNS) / 1.0e9
        print("MEAN_TIME_S", mean_s)
