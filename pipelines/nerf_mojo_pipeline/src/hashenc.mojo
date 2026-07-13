"""Phase 2 benchmark: full 1,000,000 points against the shared
hash_tables.bin, timed internally (warmup + mean over TIMED_RUNS) to match
bench_numpy.py / bench_torch_mps.py's protocol. Correctness is checked
separately (small N) by hashenc_correctness.mojo / check_correctness.py.
"""
from std.memory import UnsafePointer
from std.gpu import block_dim, block_idx, thread_idx
from std.gpu.host import DeviceContext
from std.time import perf_counter_ns

comptime dtype = DType.float32

comptime N_LEVELS = 4
comptime FEATURE_DIM = 2
comptime TABLE_SIZE = 16384
comptime TABLE_SIZE_U32 = UInt32(16384)
comptime PRIME2 = UInt32(2654435761)
comptime PRIME3 = UInt32(805459861)
comptime LEVEL_STRIDE = TABLE_SIZE * FEATURE_DIM

comptime N_POINTS = 1_000_000
comptime THREADS_PER_BLOCK = 100
comptime BLOCKS = N_POINTS // THREADS_PER_BLOCK

comptime WARMUP_RUNS = 2
comptime TIMED_RUNS = 10


def hashenc_kernel(
    points: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    tables: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    output: UnsafePointer[Scalar[dtype], MutAnyOrigin],
):
    var idx = block_idx.x * block_dim.x + thread_idx.x
    var x = points[idx * 3 + 0]
    var y = points[idx * 3 + 1]
    var z = points[idx * 3 + 2]

    # ---- level 0: dense, res=16 ----
    var scaled_x0 = x * 16.0
    var scaled_y0 = y * 16.0
    var scaled_z0 = z * 16.0
    var i0 = Int(scaled_x0)
    var j0 = Int(scaled_y0)
    var k0 = Int(scaled_z0)
    var fx0 = scaled_x0 - Scalar[dtype](i0)
    var fy0 = scaled_y0 - Scalar[dtype](j0)
    var fz0 = scaled_z0 - Scalar[dtype](k0)
    var f0_0: Scalar[dtype] = 0.0
    var f0_1: Scalar[dtype] = 0.0
    for corner in range(8):
        var dx = corner & 1
        var dy = (corner >> 1) & 1
        var dz = (corner >> 2) & 1
        var ci = i0 + dx
        var cj = j0 + dy
        var ck = k0 + dz
        var table_idx = ci + cj * 17 + ck * 17 * 17
        var wx = fx0 if dx == 1 else (Scalar[dtype](1.0) - fx0)
        var wy = fy0 if dy == 1 else (Scalar[dtype](1.0) - fy0)
        var wz = fz0 if dz == 1 else (Scalar[dtype](1.0) - fz0)
        var weight = wx * wy * wz
        var base = 0 * LEVEL_STRIDE + table_idx * FEATURE_DIM
        f0_0 += weight * tables[base + 0]
        f0_1 += weight * tables[base + 1]
    output[idx * 8 + 0] = f0_0
    output[idx * 8 + 1] = f0_1

    # ---- level 1: hashed, res=32 ----
    var scaled_x1 = x * 32.0
    var scaled_y1 = y * 32.0
    var scaled_z1 = z * 32.0
    var i1 = Int(scaled_x1)
    var j1 = Int(scaled_y1)
    var k1 = Int(scaled_z1)
    var fx1 = scaled_x1 - Scalar[dtype](i1)
    var fy1 = scaled_y1 - Scalar[dtype](j1)
    var fz1 = scaled_z1 - Scalar[dtype](k1)
    var f1_0: Scalar[dtype] = 0.0
    var f1_1: Scalar[dtype] = 0.0
    for corner in range(8):
        var dx = corner & 1
        var dy = (corner >> 1) & 1
        var dz = (corner >> 2) & 1
        var ci = UInt32(i1 + dx)
        var cj = UInt32(j1 + dy)
        var ck = UInt32(k1 + dz)
        var h = ci ^ (cj * PRIME2) ^ (ck * PRIME3)
        var table_idx = Int(h % TABLE_SIZE_U32)
        var wx = fx1 if dx == 1 else (Scalar[dtype](1.0) - fx1)
        var wy = fy1 if dy == 1 else (Scalar[dtype](1.0) - fy1)
        var wz = fz1 if dz == 1 else (Scalar[dtype](1.0) - fz1)
        var weight = wx * wy * wz
        var base = 1 * LEVEL_STRIDE + table_idx * FEATURE_DIM
        f1_0 += weight * tables[base + 0]
        f1_1 += weight * tables[base + 1]
    output[idx * 8 + 2] = f1_0
    output[idx * 8 + 3] = f1_1

    # ---- level 2: hashed, res=64 ----
    var scaled_x2 = x * 64.0
    var scaled_y2 = y * 64.0
    var scaled_z2 = z * 64.0
    var i2 = Int(scaled_x2)
    var j2 = Int(scaled_y2)
    var k2 = Int(scaled_z2)
    var fx2 = scaled_x2 - Scalar[dtype](i2)
    var fy2 = scaled_y2 - Scalar[dtype](j2)
    var fz2 = scaled_z2 - Scalar[dtype](k2)
    var f2_0: Scalar[dtype] = 0.0
    var f2_1: Scalar[dtype] = 0.0
    for corner in range(8):
        var dx = corner & 1
        var dy = (corner >> 1) & 1
        var dz = (corner >> 2) & 1
        var ci = UInt32(i2 + dx)
        var cj = UInt32(j2 + dy)
        var ck = UInt32(k2 + dz)
        var h = ci ^ (cj * PRIME2) ^ (ck * PRIME3)
        var table_idx = Int(h % TABLE_SIZE_U32)
        var wx = fx2 if dx == 1 else (Scalar[dtype](1.0) - fx2)
        var wy = fy2 if dy == 1 else (Scalar[dtype](1.0) - fy2)
        var wz = fz2 if dz == 1 else (Scalar[dtype](1.0) - fz2)
        var weight = wx * wy * wz
        var base = 2 * LEVEL_STRIDE + table_idx * FEATURE_DIM
        f2_0 += weight * tables[base + 0]
        f2_1 += weight * tables[base + 1]
    output[idx * 8 + 4] = f2_0
    output[idx * 8 + 5] = f2_1

    # ---- level 3: hashed, res=128 ----
    var scaled_x3 = x * 128.0
    var scaled_y3 = y * 128.0
    var scaled_z3 = z * 128.0
    var i3 = Int(scaled_x3)
    var j3 = Int(scaled_y3)
    var k3 = Int(scaled_z3)
    var fx3 = scaled_x3 - Scalar[dtype](i3)
    var fy3 = scaled_y3 - Scalar[dtype](j3)
    var fz3 = scaled_z3 - Scalar[dtype](k3)
    var f3_0: Scalar[dtype] = 0.0
    var f3_1: Scalar[dtype] = 0.0
    for corner in range(8):
        var dx = corner & 1
        var dy = (corner >> 1) & 1
        var dz = (corner >> 2) & 1
        var ci = UInt32(i3 + dx)
        var cj = UInt32(j3 + dy)
        var ck = UInt32(k3 + dz)
        var h = ci ^ (cj * PRIME2) ^ (ck * PRIME3)
        var table_idx = Int(h % TABLE_SIZE_U32)
        var wx = fx3 if dx == 1 else (Scalar[dtype](1.0) - fx3)
        var wy = fy3 if dy == 1 else (Scalar[dtype](1.0) - fy3)
        var wz = fz3 if dz == 1 else (Scalar[dtype](1.0) - fz3)
        var weight = wx * wy * wz
        var base = 3 * LEVEL_STRIDE + table_idx * FEATURE_DIM
        f3_0 += weight * tables[base + 0]
        f3_1 += weight * tables[base + 1]
    output[idx * 8 + 6] = f3_0
    output[idx * 8 + 7] = f3_1


def main() raises:
    var points_file = open("data/hashenc/points.bin", "r")
    var points_bytes = points_file.read_bytes()
    var points_host = points_bytes.unsafe_ptr().bitcast[Scalar[dtype]]()

    var tables_file = open("data/hashenc/hash_tables.bin", "r")
    var tables_bytes = tables_file.read_bytes()
    var tables_host = tables_bytes.unsafe_ptr().bitcast[Scalar[dtype]]()

    with DeviceContext(api="metal") as ctx:
        var points_buf = ctx.enqueue_create_buffer[dtype](N_POINTS * 3)
        var tables_buf = ctx.enqueue_create_buffer[dtype](N_LEVELS * LEVEL_STRIDE)
        var out_buf = ctx.enqueue_create_buffer[dtype](N_POINTS * 8)

        with points_buf.map_to_host() as points_h:
            for i in range(N_POINTS * 3):
                points_h[i] = points_host[i]
        with tables_buf.map_to_host() as tables_h:
            for i in range(N_LEVELS * LEVEL_STRIDE):
                tables_h[i] = tables_host[i]

        for _ in range(WARMUP_RUNS):
            ctx.enqueue_function[hashenc_kernel](
                points_buf, tables_buf, out_buf,
                grid_dim=BLOCKS,
                block_dim=THREADS_PER_BLOCK,
            )
        ctx.synchronize()

        var total_ns: Int = 0
        for _ in range(TIMED_RUNS):
            var t0 = perf_counter_ns()
            ctx.enqueue_function[hashenc_kernel](
                points_buf, tables_buf, out_buf,
                grid_dim=BLOCKS,
                block_dim=THREADS_PER_BLOCK,
            )
            ctx.synchronize()
            var t1 = perf_counter_ns()
            total_ns += t1 - t0

        var mean_s = Float64(total_ns) / Float64(TIMED_RUNS) / 1.0e9
        print("MEAN_TIME_S", mean_s)
