from std.memory import UnsafePointer
from std.gpu import thread_idx
from std.gpu.host import DeviceContext
from std.testing import assert_equal

comptime SIZE = 16
comptime dtype = DType.float32


def scale_and_offset(
    output: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    a: UnsafePointer[Scalar[dtype], MutAnyOrigin],
):
    var i = thread_idx.x
    output[i] = a[i] * 2.0 + Scalar[dtype](i)


def main() raises:
    with DeviceContext(api="metal") as ctx:
        var out = ctx.enqueue_create_buffer[dtype](SIZE)
        out.enqueue_fill(0)
        var a = ctx.enqueue_create_buffer[dtype](SIZE)
        a.enqueue_fill(0)
        with a.map_to_host() as a_host:
            for i in range(SIZE):
                a_host[i] = Scalar[dtype](i)

        ctx.enqueue_function[scale_and_offset](
            out,
            a,
            grid_dim=1,
            block_dim=SIZE,
        )
        ctx.synchronize()

        with out.map_to_host() as out_host:
            print("out:", out_host)
            for i in range(SIZE):
                var expected = Scalar[dtype](i) * 2.0 + Scalar[dtype](i)
                assert_equal(out_host[i], expected)
            print("Phase 0 smoke kernel complete on Metal ✅")
