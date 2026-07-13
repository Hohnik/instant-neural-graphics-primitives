"""Phase 5 benchmark: full N=49,152 real camera rays marched against the
real occupancy grid, timed internally (warmup + mean over TIMED_RUNS) to
match bench_numpy.py / bench_torch_mps.py's protocol. Also reports the
mean fraction of MAX_SAMPLES candidates actually evaluated, to quantify
the real compute-avoidance the occupancy grid buys.
"""
from std.memory import UnsafePointer
from std.gpu import block_dim, block_idx, thread_idx
from std.gpu.host import DeviceContext
from std.math import exp, sin
from std.time import perf_counter_ns

comptime dtype = DType.float32

comptime MAX_SAMPLES = 1024
comptime EPSILON = Float32(1e-4)
comptime GRID_RES = 128
comptime GRID_LEVEL_STRIDE = GRID_RES * GRID_RES * GRID_RES
comptime N_LEVELS = 4

comptime N_RAYS = 49152
comptime THREADS_PER_GROUP = 128
comptime GROUPS = N_RAYS // THREADS_PER_GROUP

comptime WARMUP_RUNS = 1
comptime TIMED_RUNS = 5


def march_kernel(
    origins: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    directions: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    aabbs: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    occupancy: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    out_color: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    out_count: UnsafePointer[Scalar[dtype], MutAnyOrigin],
):
    var idx = block_idx.x * block_dim.x + thread_idx.x
    var ox = origins[idx * 3 + 0]
    var oy = origins[idx * 3 + 1]
    var oz = origins[idx * 3 + 2]
    var dx = directions[idx * 3 + 0]
    var dy = directions[idx * 3 + 1]
    var dz = directions[idx * 3 + 2]

    var lo_x = aabbs[3 * 6 + 0]
    var lo_y = aabbs[3 * 6 + 1]
    var lo_z = aabbs[3 * 6 + 2]
    var hi_x = aabbs[3 * 6 + 3]
    var hi_y = aabbs[3 * 6 + 4]
    var hi_z = aabbs[3 * 6 + 5]

    var inv_dx = 1.0 / dx if dx != 0.0 else Float32(1e8)
    var inv_dy = 1.0 / dy if dy != 0.0 else Float32(1e8)
    var inv_dz = 1.0 / dz if dz != 0.0 else Float32(1e8)

    var t0x = (lo_x - ox) * inv_dx
    var t1x = (hi_x - ox) * inv_dx
    var t0y = (lo_y - oy) * inv_dy
    var t1y = (hi_y - oy) * inv_dy
    var t0z = (lo_z - oz) * inv_dz
    var t1z = (hi_z - oz) * inv_dz

    var tminx = t0x if t0x < t1x else t1x
    var tmaxx = t0x if t0x > t1x else t1x
    var tminy = t0y if t0y < t1y else t1y
    var tmaxy = t0y if t0y > t1y else t1y
    var tminz = t0z if t0z < t1z else t1z
    var tmaxz = t0z if t0z > t1z else t1z

    var t_near = tminx
    t_near = t_near if t_near > tminy else tminy
    t_near = t_near if t_near > tminz else tminz
    t_near = t_near if t_near > 0.0 else Float32(0.0)

    var t_far = tmaxx
    t_far = t_far if t_far < tmaxy else tmaxy
    t_far = t_far if t_far < tmaxz else tmaxz

    var step = (t_far - t_near) / Float32(MAX_SAMPLES)

    var T: Scalar[dtype] = 1.0
    var color_r: Scalar[dtype] = 0.0
    var color_g: Scalar[dtype] = 0.0
    var color_b: Scalar[dtype] = 0.0
    var evaluated: Scalar[dtype] = 0.0

    for s in range(MAX_SAMPLES):
        if T < EPSILON:
            break
        var t = t_near + (Float32(s) + 0.5) * step
        var px = ox + dx * t
        var py = oy + dy * t
        var pz = oz + dz * t

        var occ_val: Scalar[dtype] = 0.0
        var resolved = False
        for level in range(N_LEVELS):
            if resolved:
                break
            var llo_x = aabbs[level * 6 + 0]
            var llo_y = aabbs[level * 6 + 1]
            var llo_z = aabbs[level * 6 + 2]
            var lhi_x = aabbs[level * 6 + 3]
            var lhi_y = aabbs[level * 6 + 4]
            var lhi_z = aabbs[level * 6 + 5]
            if px >= llo_x and px < lhi_x and py >= llo_y and py < lhi_y and pz >= llo_z and pz < lhi_z:
                var nx = (px - llo_x) / (lhi_x - llo_x)
                var ny = (py - llo_y) / (lhi_y - llo_y)
                var nz = (pz - llo_z) / (lhi_z - llo_z)
                var ix = Int(nx * Float32(GRID_RES))
                var iy = Int(ny * Float32(GRID_RES))
                var iz = Int(nz * Float32(GRID_RES))
                ix = ix if ix < GRID_RES - 1 else GRID_RES - 1
                iy = iy if iy < GRID_RES - 1 else GRID_RES - 1
                iz = iz if iz < GRID_RES - 1 else GRID_RES - 1
                var grid_idx = level * GRID_LEVEL_STRIDE + ix * GRID_RES * GRID_RES + iy * GRID_RES + iz
                occ_val = occupancy[grid_idx]
                resolved = True

        if occ_val < 0.5:
            continue

        evaluated += 1.0
        var r2 = px * px + py * py + pz * pz
        var sigma = Float32(4.0) * exp(-r2 * 2.0)
        var rgb_r = Float32(0.5) + Float32(0.5) * sin(px * 5.0)
        var rgb_g = Float32(0.5) + Float32(0.5) * sin(py * 5.0)
        var rgb_b = Float32(0.5) + Float32(0.5) * sin(pz * 5.0)

        var alpha = Float32(1.0) - exp(-sigma * step)
        var weight = T * alpha
        color_r += weight * rgb_r
        color_g += weight * rgb_g
        color_b += weight * rgb_b
        T *= Float32(1.0) - alpha

    out_color[idx * 3 + 0] = color_r
    out_color[idx * 3 + 1] = color_g
    out_color[idx * 3 + 2] = color_b
    out_count[idx] = evaluated


def main() raises:
    var origins_file = open("data/occupancy/ray_origins.bin", "r")
    var origins_bytes = origins_file.read_bytes()
    var origins_host = origins_bytes.unsafe_ptr().bitcast[Scalar[dtype]]()

    var directions_file = open("data/occupancy/ray_directions.bin", "r")
    var directions_bytes = directions_file.read_bytes()
    var directions_host = directions_bytes.unsafe_ptr().bitcast[Scalar[dtype]]()

    var aabbs_file = open("data/occupancy/aabbs.bin", "r")
    var aabbs_bytes = aabbs_file.read_bytes()
    var aabbs_host = aabbs_bytes.unsafe_ptr().bitcast[Scalar[dtype]]()

    var occ_file = open("data/occupancy/occupancy.bin", "r")
    var occ_bytes = occ_file.read_bytes()
    var occ_host = occ_bytes.unsafe_ptr().bitcast[Scalar[dtype]]()

    comptime N_AABB_FLOATS = 4 * 6
    comptime N_OCC_FLOATS = N_LEVELS * GRID_LEVEL_STRIDE

    with DeviceContext(api="metal") as ctx:
        var origins_buf = ctx.enqueue_create_buffer[dtype](N_RAYS * 3)
        var directions_buf = ctx.enqueue_create_buffer[dtype](N_RAYS * 3)
        var aabbs_buf = ctx.enqueue_create_buffer[dtype](N_AABB_FLOATS)
        var occ_buf = ctx.enqueue_create_buffer[dtype](N_OCC_FLOATS)
        var color_buf = ctx.enqueue_create_buffer[dtype](N_RAYS * 3)
        var count_buf = ctx.enqueue_create_buffer[dtype](N_RAYS)

        with origins_buf.map_to_host() as h:
            for i in range(N_RAYS * 3):
                h[i] = origins_host[i]
        with directions_buf.map_to_host() as h:
            for i in range(N_RAYS * 3):
                h[i] = directions_host[i]
        with aabbs_buf.map_to_host() as h:
            for i in range(N_AABB_FLOATS):
                h[i] = aabbs_host[i]
        with occ_buf.map_to_host() as h:
            for i in range(N_OCC_FLOATS):
                h[i] = occ_host[i]

        for _ in range(WARMUP_RUNS):
            ctx.enqueue_function[march_kernel](
                origins_buf, directions_buf, aabbs_buf, occ_buf, color_buf, count_buf,
                grid_dim=GROUPS, block_dim=THREADS_PER_GROUP,
            )
        ctx.synchronize()

        var total_ns: Int = 0
        for _ in range(TIMED_RUNS):
            var t0 = perf_counter_ns()
            ctx.enqueue_function[march_kernel](
                origins_buf, directions_buf, aabbs_buf, occ_buf, color_buf, count_buf,
                grid_dim=GROUPS, block_dim=THREADS_PER_GROUP,
            )
            ctx.synchronize()
            var t1 = perf_counter_ns()
            total_ns += t1 - t0

        var mean_s = Float64(total_ns) / Float64(TIMED_RUNS) / 1.0e9
        print("MEAN_TIME_S", mean_s)

        with count_buf.map_to_host() as count_h:
            var total_evaluated: Float64 = 0.0
            for i in range(N_RAYS):
                total_evaluated += Float64(count_h[i])
            var mean_fraction = total_evaluated / Float64(N_RAYS) / Float64(MAX_SAMPLES)
            print("MEAN_EVALUATED_FRACTION", mean_fraction)
