"""Phase 3 Float16-storage variant correctness check: same fused-kernel
structure as mlp_fused_correctness.mojo, but weights/input/activations are
stored as Float16 (halving memory traffic vs Float32), with Float32
accumulation during the matmul reductions to keep error in check. A pure
bandwidth/register-pressure trick, decoupled from the tensor-core question
(no dedicated matrix hardware on M1-M4 either way - see MOJO_NGP_PLAN.md SS4/6).
Looser tolerance expected than the fp32 variants.
"""
from std.memory import UnsafePointer
from std.gpu import barrier, block_dim, block_idx, thread_idx
from std.gpu.host import DeviceContext
from std.gpu.memory import AddressSpace
from layout.tile_layout import row_major
from layout.tile_tensor import stack_allocation

comptime dtype16 = DType.float16
comptime dtype32 = DType.float32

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

comptime N_ROWS_SMALL = 1000
comptime GROUPS_SMALL = N_ROWS_SMALL // ROWS_PER_GROUP


def mlp_fused_fp16_kernel(
    x: UnsafePointer[Scalar[dtype16], MutAnyOrigin],
    weights: UnsafePointer[Scalar[dtype16], MutAnyOrigin],
    output: UnsafePointer[Scalar[dtype32], MutAnyOrigin],
):
    var w_shared = stack_allocation[
        dtype=dtype16, address_space=AddressSpace.SHARED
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

        var h1 = InlineArray[Scalar[dtype16], HIDDEN_DIM](fill=0)
        for j in range(HIDDEN_DIM):
            var acc: Scalar[dtype32] = Scalar[dtype32](w_shared[0, B1_OFFSET + j])
            for k in range(INPUT_DIM):
                acc += Scalar[dtype32](x[row * INPUT_DIM + k]) * Scalar[dtype32](w_shared[0, W1_OFFSET + k * HIDDEN_DIM + j])
            var relu = acc if acc > 0.0 else Scalar[dtype32](0.0)
            h1[j] = Scalar[dtype16](relu)

        var h2 = InlineArray[Scalar[dtype16], HIDDEN_DIM](fill=0)
        for j in range(HIDDEN_DIM):
            var acc: Scalar[dtype32] = Scalar[dtype32](w_shared[0, B2_OFFSET + j])
            for k in range(HIDDEN_DIM):
                acc += Scalar[dtype32](h1[k]) * Scalar[dtype32](w_shared[0, W2_OFFSET + k * HIDDEN_DIM + j])
            var relu = acc if acc > 0.0 else Scalar[dtype32](0.0)
            h2[j] = Scalar[dtype16](relu)

        for j in range(OUTPUT_DIM):
            var acc: Scalar[dtype32] = Scalar[dtype32](w_shared[0, B3_OFFSET + j])
            for k in range(HIDDEN_DIM):
                acc += Scalar[dtype32](h2[k]) * Scalar[dtype32](w_shared[0, W3_OFFSET + k * OUTPUT_DIM + j])
            output[row * OUTPUT_DIM + j] = acc


def main() raises:
    var x_file = open("data/mlp/input_fp16.bin", "r")
    var x_bytes = x_file.read_bytes()
    var x_host = x_bytes.unsafe_ptr().bitcast[Scalar[dtype16]]()

    var w_file = open("data/mlp/weights_fp16.bin", "r")
    var w_bytes = w_file.read_bytes()
    var w_host = w_bytes.unsafe_ptr().bitcast[Scalar[dtype16]]()

    with DeviceContext(api="metal") as ctx:
        var x_buf = ctx.enqueue_create_buffer[dtype16](N_ROWS_SMALL * INPUT_DIM)
        var w_buf = ctx.enqueue_create_buffer[dtype16](N_WEIGHTS)
        var out_buf = ctx.enqueue_create_buffer[dtype32](N_ROWS_SMALL * OUTPUT_DIM)

        with x_buf.map_to_host() as x_h:
            for i in range(N_ROWS_SMALL * INPUT_DIM):
                x_h[i] = x_host[i]
        with w_buf.map_to_host() as w_h:
            for i in range(N_WEIGHTS):
                w_h[i] = w_host[i]

        ctx.enqueue_function[mlp_fused_fp16_kernel](
            x_buf, w_buf, out_buf, grid_dim=GROUPS_SMALL, block_dim=THREADS_PER_GROUP,
        )
        ctx.synchronize()

        with out_buf.map_to_host() as out_h:
            for i in range(N_ROWS_SMALL):
                print(
                    out_h[i * OUTPUT_DIM + 0], out_h[i * OUTPUT_DIM + 1],
                    out_h[i * OUTPUT_DIM + 2], out_h[i * OUTPUT_DIM + 3],
                )
