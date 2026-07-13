"""Phase 3 SKEW-analog experiment: same fused kernel as bench_mlp_fused.mojo,
but W1/W2 are stored in threadgroup memory with each "row" (contraction-dim
slice) padded by PAD extra floats, so the row stride isn't the same clean
power-of-2-friendly value as the tightly-packed layout. Mirrors tiny-cuda-nn's
`SKEW` shared-memory padding technique (see MOJO_NGP_PLAN.md SS6) - tested
empirically here since Apple's threadgroup-memory bank geometry is
undocumented and the CUDA constant (8) has no reason to carry over.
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
comptime PAD = 4

# Global (source, tightly-packed) offsets into weights.bin - unchanged layout.
comptime G_W1_OFFSET = 0
comptime G_B1_OFFSET = INPUT_DIM * HIDDEN_DIM
comptime G_W2_OFFSET = G_B1_OFFSET + HIDDEN_DIM
comptime G_B2_OFFSET = G_W2_OFFSET + HIDDEN_DIM * HIDDEN_DIM
comptime G_W3_OFFSET = G_B2_OFFSET + HIDDEN_DIM
comptime G_B3_OFFSET = G_W3_OFFSET + HIDDEN_DIM * OUTPUT_DIM
comptime N_WEIGHTS_GLOBAL = G_B3_OFFSET + OUTPUT_DIM

# Shared (destination, padded) offsets: W1/W2 rows padded by PAD floats.
comptime S_W1_OFFSET = 0
comptime S_B1_OFFSET = INPUT_DIM * (HIDDEN_DIM + PAD)
comptime S_W2_OFFSET = S_B1_OFFSET + HIDDEN_DIM
comptime S_B2_OFFSET = S_W2_OFFSET + HIDDEN_DIM * (HIDDEN_DIM + PAD)
comptime S_W3_OFFSET = S_B2_OFFSET + HIDDEN_DIM
comptime S_B3_OFFSET = S_W3_OFFSET + HIDDEN_DIM * OUTPUT_DIM
comptime N_WEIGHTS_SHARED = S_B3_OFFSET + OUTPUT_DIM

comptime THREADS_PER_GROUP = 100
comptime ROWS_PER_THREAD = 10
comptime ROWS_PER_GROUP = THREADS_PER_GROUP * ROWS_PER_THREAD

comptime N_ROWS = 1_000_000
comptime GROUPS = N_ROWS // ROWS_PER_GROUP

comptime WARMUP_RUNS = 2
comptime TIMED_RUNS = 10


def mlp_fused_padded_kernel(
    x: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    weights: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    output: UnsafePointer[Scalar[dtype], MutAnyOrigin],
):
    var w_shared = stack_allocation[
        dtype=dtype, address_space=AddressSpace.SHARED
    ](row_major[1, N_WEIGHTS_SHARED]())

    var tid = thread_idx.x

    # W1: 32 rows x 64 cols, global row stride 64, shared row stride 64+PAD
    var idx1 = tid
    while idx1 < INPUT_DIM * HIDDEN_DIM:
        var k = idx1 // HIDDEN_DIM
        var j = idx1 % HIDDEN_DIM
        w_shared[0, S_W1_OFFSET + k * (HIDDEN_DIM + PAD) + j] = weights[G_W1_OFFSET + idx1]
        idx1 += THREADS_PER_GROUP

    var idx_b1 = tid
    while idx_b1 < HIDDEN_DIM:
        w_shared[0, S_B1_OFFSET + idx_b1] = weights[G_B1_OFFSET + idx_b1]
        idx_b1 += THREADS_PER_GROUP

    # W2: 64 rows x 64 cols, global row stride 64, shared row stride 64+PAD
    var idx2 = tid
    while idx2 < HIDDEN_DIM * HIDDEN_DIM:
        var k = idx2 // HIDDEN_DIM
        var j = idx2 % HIDDEN_DIM
        w_shared[0, S_W2_OFFSET + k * (HIDDEN_DIM + PAD) + j] = weights[G_W2_OFFSET + idx2]
        idx2 += THREADS_PER_GROUP

    var idx_b2 = tid
    while idx_b2 < HIDDEN_DIM:
        w_shared[0, S_B2_OFFSET + idx_b2] = weights[G_B2_OFFSET + idx_b2]
        idx_b2 += THREADS_PER_GROUP

    var idx3 = tid
    while idx3 < HIDDEN_DIM * OUTPUT_DIM:
        w_shared[0, S_W3_OFFSET + idx3] = weights[G_W3_OFFSET + idx3]
        idx3 += THREADS_PER_GROUP

    var idx_b3 = tid
    while idx_b3 < OUTPUT_DIM:
        w_shared[0, S_B3_OFFSET + idx_b3] = weights[G_B3_OFFSET + idx_b3]
        idx_b3 += THREADS_PER_GROUP

    barrier()

    var group_base = block_idx.x * ROWS_PER_GROUP
    var row_start = group_base + tid * ROWS_PER_THREAD

    for r in range(ROWS_PER_THREAD):
        var row = row_start + r

        var h1 = InlineArray[Scalar[dtype], HIDDEN_DIM](fill=0)
        for j in range(HIDDEN_DIM):
            var acc = w_shared[0, S_B1_OFFSET + j]
            for k in range(INPUT_DIM):
                acc += x[row * INPUT_DIM + k] * w_shared[0, S_W1_OFFSET + k * (HIDDEN_DIM + PAD) + j]
            h1[j] = acc if acc > 0.0 else Scalar[dtype](0.0)

        var h2 = InlineArray[Scalar[dtype], HIDDEN_DIM](fill=0)
        for j in range(HIDDEN_DIM):
            var acc = w_shared[0, S_B2_OFFSET + j]
            for k in range(HIDDEN_DIM):
                acc += h1[k] * w_shared[0, S_W2_OFFSET + k * (HIDDEN_DIM + PAD) + j]
            h2[j] = acc if acc > 0.0 else Scalar[dtype](0.0)

        for j in range(OUTPUT_DIM):
            var acc = w_shared[0, S_B3_OFFSET + j]
            for k in range(HIDDEN_DIM):
                acc += h2[k] * w_shared[0, S_W3_OFFSET + k * OUTPUT_DIM + j]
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
        var w_buf = ctx.enqueue_create_buffer[dtype](N_WEIGHTS_GLOBAL)
        var out_buf = ctx.enqueue_create_buffer[dtype](N_ROWS * OUTPUT_DIM)

        with x_buf.map_to_host() as x_h:
            for i in range(N_ROWS * INPUT_DIM):
                x_h[i] = x_host[i]
        with w_buf.map_to_host() as w_h:
            for i in range(N_WEIGHTS_GLOBAL):
                w_h[i] = w_host[i]

        for _ in range(WARMUP_RUNS):
            ctx.enqueue_function[mlp_fused_padded_kernel](
                x_buf, w_buf, out_buf, grid_dim=GROUPS, block_dim=THREADS_PER_GROUP,
            )
        ctx.synchronize()

        var total_ns: Int = 0
        for _ in range(TIMED_RUNS):
            var t0 = perf_counter_ns()
            ctx.enqueue_function[mlp_fused_padded_kernel](
                x_buf, w_buf, out_buf, grid_dim=GROUPS, block_dim=THREADS_PER_GROUP,
            )
            ctx.synchronize()
            var t1 = perf_counter_ns()
            total_ns += t1 - t0

        var mean_s = Float64(total_ns) / Float64(TIMED_RUNS) / 1.0e9
        print("MEAN_TIME_S", mean_s)
