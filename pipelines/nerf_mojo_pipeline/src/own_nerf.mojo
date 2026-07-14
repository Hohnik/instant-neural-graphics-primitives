"""Full render using OUR OWN trained model (training/train.py). Real
density+color network (verified byte-exact against
training/eval_reference.py's numpy implementation, see
training/test_eval.mojo), gated by OUR OWN occupancy grid (baked from this
same model's density field by training/export_weights.py's
build_occupancy_grid - a single dense level over the model's own fixed
[-1.5,1.5]^3 box, not the old tcnn-checkpoint's 4-level cascaded grid,
which didn't correspond to this model's occupied region at all and
produced a near-black render when reused).

The MLP weights (too large for threadgroup memory) and the hash tables
are both read directly from device memory per-lookup.
"""
from std.memory import UnsafePointer
from std.gpu import block_dim, block_idx, thread_idx
from std.gpu.host import DeviceContext
from std.math import exp
from std.time import perf_counter_ns

comptime dtype = DType.float32

comptime N_LEVELS = 16
comptime TABLE_SIZE = 131072
comptime FEATURES_PER_LEVEL = 2
comptime LEVEL_STRIDE = TABLE_SIZE * FEATURES_PER_LEVEL
comptime PRIME2 = UInt32(2654435761)
comptime PRIME3 = UInt32(805459861)

comptime RES0 = 16
comptime RES1 = 19
comptime RES2 = 23
comptime RES3 = 28
comptime RES4 = 34
comptime RES5 = 40
comptime RES6 = 49
comptime RES7 = 58
comptime RES8 = 70
comptime RES9 = 84
comptime RES10 = 102
comptime RES11 = 122
comptime RES12 = 147
comptime RES13 = 177
comptime RES14 = 213
comptime RES15 = 256

# object-centered scene box - must match training/dataset.py
comptime AABB_LO_X = Float32(-0.95)
comptime AABB_LO_Y = Float32(-1.05)
comptime AABB_LO_Z = Float32(-2.9)
comptime AABB_HI_X = Float32(1.05)
comptime AABB_HI_Y = Float32(0.95)
comptime AABB_HI_Z = Float32(-0.9)
comptime AABB_SIZE = Float32(2.0)  # cube edge length

comptime DENSITY_IN = 32
comptime DENSITY_HIDDEN = 64
comptime DENSITY_OUT = 16
comptime GEO_FEAT_DIM = 16  # full density-net output, density logit included

comptime SH_DIM = 16
comptime COLOR_IN = 32
comptime COLOR_HIDDEN = 64
comptime COLOR_OUT = 3

comptime DENSITY_W1_SIZE = DENSITY_HIDDEN * DENSITY_IN
comptime DENSITY_B1_SIZE = DENSITY_HIDDEN
comptime DENSITY_W2_SIZE = DENSITY_OUT * DENSITY_HIDDEN
comptime DENSITY_B2_SIZE = DENSITY_OUT
comptime COLOR_W1_SIZE = COLOR_HIDDEN * COLOR_IN
comptime COLOR_B1_SIZE = COLOR_HIDDEN
comptime COLOR_WH_SIZE = COLOR_HIDDEN * COLOR_HIDDEN
comptime COLOR_BH_SIZE = COLOR_HIDDEN
comptime COLOR_WOUT_SIZE = COLOR_OUT * COLOR_HIDDEN
comptime COLOR_BOUT_SIZE = COLOR_OUT

comptime OFF_DENSITY_W1 = 0
comptime OFF_DENSITY_B1 = OFF_DENSITY_W1 + DENSITY_W1_SIZE
comptime OFF_DENSITY_W2 = OFF_DENSITY_B1 + DENSITY_B1_SIZE
comptime OFF_DENSITY_B2 = OFF_DENSITY_W2 + DENSITY_W2_SIZE
comptime OFF_COLOR_W1 = OFF_DENSITY_B2 + DENSITY_B2_SIZE
comptime OFF_COLOR_B1 = OFF_COLOR_W1 + COLOR_W1_SIZE
comptime OFF_COLOR_WH = OFF_COLOR_B1 + COLOR_B1_SIZE
comptime OFF_COLOR_BH = OFF_COLOR_WH + COLOR_WH_SIZE
comptime OFF_COLOR_WOUT = OFF_COLOR_BH + COLOR_BH_SIZE
comptime OFF_COLOR_BOUT = OFF_COLOR_WOUT + COLOR_WOUT_SIZE
comptime TOTAL_MLP_WEIGHTS = OFF_COLOR_BOUT + COLOR_BOUT_SIZE

comptime MAX_SAMPLES = 512
comptime EPSILON = Float32(1e-4)
comptime GRID_RES = 128
comptime GRID_SIZE = GRID_RES * GRID_RES * GRID_RES

comptime N_FRAMES = 160  # must match N_OUT_FRAMES in scripts/generate_flythrough_rays.py
comptime FRAME_WIDTH = 300
comptime FRAME_HEIGHT = 225
comptime N_RAYS = N_FRAMES * FRAME_WIDTH * FRAME_HEIGHT
comptime THREADS_PER_GROUP = 64
comptime GROUPS = N_RAYS // THREADS_PER_GROUP


def hash_level(
    px: Scalar[dtype], py: Scalar[dtype], pz: Scalar[dtype],
    resolution: Int, level: Int,
    hash_tables: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    mut feat: InlineArray[Scalar[dtype], DENSITY_IN],
    feat_offset: Int,
):
    var scaled_x = px * Scalar[dtype](resolution - 1)
    var scaled_y = py * Scalar[dtype](resolution - 1)
    var scaled_z = pz * Scalar[dtype](resolution - 1)

    var i0 = Int(scaled_x)
    var j0 = Int(scaled_y)
    var k0 = Int(scaled_z)
    i0 = i0 if i0 < resolution - 2 else resolution - 2
    j0 = j0 if j0 < resolution - 2 else resolution - 2
    k0 = k0 if k0 < resolution - 2 else resolution - 2
    i0 = i0 if i0 > 0 else 0
    j0 = j0 if j0 > 0 else 0
    k0 = k0 if k0 > 0 else 0

    var fx = scaled_x - Scalar[dtype](i0)
    var fy = scaled_y - Scalar[dtype](j0)
    var fz = scaled_z - Scalar[dtype](k0)

    var f0: Scalar[dtype] = 0.0
    var f1: Scalar[dtype] = 0.0
    var base_offset = level * LEVEL_STRIDE
    for corner in range(8):
        var dx = corner & 1
        var dy = (corner >> 1) & 1
        var dz = (corner >> 2) & 1
        var ci = UInt32(i0 + dx)
        var cj = UInt32(j0 + dy)
        var ck = UInt32(k0 + dz)
        # tcnn's grid_index: dense (collision-free) indexing while the
        # level's full grid fits the table, coherent-prime hash after
        var table_idx: Int
        if resolution * resolution * resolution <= TABLE_SIZE:
            table_idx = (i0 + dx) + (j0 + dy) * resolution + (k0 + dz) * resolution * resolution
        else:
            var h = ci ^ (cj * PRIME2) ^ (ck * PRIME3)
            table_idx = Int(h % UInt32(TABLE_SIZE))

        var wx = fx if dx == 1 else (Scalar[dtype](1.0) - fx)
        var wy = fy if dy == 1 else (Scalar[dtype](1.0) - fy)
        var wz = fz if dz == 1 else (Scalar[dtype](1.0) - fz)
        var weight = wx * wy * wz

        var entry = base_offset + table_idx * FEATURES_PER_LEVEL
        f0 += weight * hash_tables[entry + 0]
        f1 += weight * hash_tables[entry + 1]

    feat[feat_offset] = f0
    feat[feat_offset + 1] = f1


def evaluate(
    px_raw: Scalar[dtype], py_raw: Scalar[dtype], pz_raw: Scalar[dtype],
    dx_dir: Scalar[dtype], dy_dir: Scalar[dtype], dz_dir: Scalar[dtype],
    hash_tables: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    mlp_weights: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    mut sigma_out: Scalar[dtype],
    mut r_out: Scalar[dtype], mut g_out: Scalar[dtype], mut b_out: Scalar[dtype],
):
    var px = (px_raw - AABB_LO_X) / AABB_SIZE
    var py = (py_raw - AABB_LO_Y) / AABB_SIZE
    var pz = (pz_raw - AABB_LO_Z) / AABB_SIZE
    var valid = (px >= 0.0 and px <= 1.0 and py >= 0.0 and py <= 1.0 and pz >= 0.0 and pz <= 1.0)
    px = px if px < 1.0 else Scalar[dtype](1.0)
    px = px if px > 0.0 else Scalar[dtype](0.0)
    py = py if py < 1.0 else Scalar[dtype](1.0)
    py = py if py > 0.0 else Scalar[dtype](0.0)
    pz = pz if pz < 1.0 else Scalar[dtype](1.0)
    pz = pz if pz > 0.0 else Scalar[dtype](0.0)

    var feat = InlineArray[Scalar[dtype], DENSITY_IN](fill=0)
    hash_level(px, py, pz, RES0, 0, hash_tables, feat, 0)
    hash_level(px, py, pz, RES1, 1, hash_tables, feat, 2)
    hash_level(px, py, pz, RES2, 2, hash_tables, feat, 4)
    hash_level(px, py, pz, RES3, 3, hash_tables, feat, 6)
    hash_level(px, py, pz, RES4, 4, hash_tables, feat, 8)
    hash_level(px, py, pz, RES5, 5, hash_tables, feat, 10)
    hash_level(px, py, pz, RES6, 6, hash_tables, feat, 12)
    hash_level(px, py, pz, RES7, 7, hash_tables, feat, 14)
    hash_level(px, py, pz, RES8, 8, hash_tables, feat, 16)
    hash_level(px, py, pz, RES9, 9, hash_tables, feat, 18)
    hash_level(px, py, pz, RES10, 10, hash_tables, feat, 20)
    hash_level(px, py, pz, RES11, 11, hash_tables, feat, 22)
    hash_level(px, py, pz, RES12, 12, hash_tables, feat, 24)
    hash_level(px, py, pz, RES13, 13, hash_tables, feat, 26)
    hash_level(px, py, pz, RES14, 14, hash_tables, feat, 28)
    hash_level(px, py, pz, RES15, 15, hash_tables, feat, 30)

    var h1 = InlineArray[Scalar[dtype], DENSITY_HIDDEN](fill=0)
    for o in range(DENSITY_HIDDEN):
        var acc = mlp_weights[OFF_DENSITY_B1 + o]
        for i in range(DENSITY_IN):
            acc += mlp_weights[OFF_DENSITY_W1 + o * DENSITY_IN + i] * feat[i]
        h1[o] = acc if acc > 0.0 else Scalar[dtype](0.0)

    var geo_feat = InlineArray[Scalar[dtype], GEO_FEAT_DIM](fill=0)
    var density_raw: Scalar[dtype] = 0.0
    for o in range(DENSITY_OUT):
        var acc = mlp_weights[OFF_DENSITY_B2 + o]
        for i in range(DENSITY_HIDDEN):
            acc += mlp_weights[OFF_DENSITY_W2 + o * DENSITY_HIDDEN + i] * h1[i]
        geo_feat[o] = acc
        if o == 0:
            density_raw = acc

    var sigma = exp(density_raw - 1.0)
    sigma_out = sigma if valid else Scalar[dtype](0.0)

    var xy = dx_dir * dy_dir
    var xz = dx_dir * dz_dir
    var yz = dy_dir * dz_dir
    var x2 = dx_dir * dx_dir
    var y2 = dy_dir * dy_dir
    var z2 = dz_dir * dz_dir

    var sh = InlineArray[Scalar[dtype], SH_DIM](fill=0)
    sh[0] = 0.28209479177387814
    sh[1] = -0.48860251190291987 * dy_dir
    sh[2] = 0.48860251190291987 * dz_dir
    sh[3] = -0.48860251190291987 * dx_dir
    sh[4] = 1.0925484305920792 * xy
    sh[5] = -1.0925484305920792 * yz
    sh[6] = 0.94617469575755997 * z2 - 0.31539156525251999
    sh[7] = -1.0925484305920792 * xz
    sh[8] = 0.54627421529603959 * x2 - 0.54627421529603959 * y2
    sh[9] = 0.59004358992664352 * dy_dir * (-3.0 * x2 + y2)
    sh[10] = 2.8906114426405538 * xy * dz_dir
    sh[11] = 0.45704579946446572 * dy_dir * (1.0 - 5.0 * z2)
    sh[12] = 0.3731763325901154 * dz_dir * (5.0 * z2 - 3.0)
    sh[13] = 0.45704579946446572 * dx_dir * (1.0 - 5.0 * z2)
    sh[14] = 1.4453057213202769 * dz_dir * (x2 - y2)
    sh[15] = 0.59004358992664352 * dx_dir * (-x2 + 3.0 * y2)

    var color_in = InlineArray[Scalar[dtype], COLOR_IN](fill=0)
    for i in range(SH_DIM):
        color_in[i] = sh[i]
    for i in range(GEO_FEAT_DIM):
        color_in[SH_DIM + i] = geo_feat[i]

    var c1 = InlineArray[Scalar[dtype], COLOR_HIDDEN](fill=0)
    for o in range(COLOR_HIDDEN):
        var acc = mlp_weights[OFF_COLOR_B1 + o]
        for i in range(COLOR_IN):
            acc += mlp_weights[OFF_COLOR_W1 + o * COLOR_IN + i] * color_in[i]
        c1[o] = acc if acc > 0.0 else Scalar[dtype](0.0)

    var ch = InlineArray[Scalar[dtype], COLOR_HIDDEN](fill=0)
    for o in range(COLOR_HIDDEN):
        var acc = mlp_weights[OFF_COLOR_BH + o]
        for i in range(COLOR_HIDDEN):
            acc += mlp_weights[OFF_COLOR_WH + o * COLOR_HIDDEN + i] * c1[i]
        ch[o] = acc if acc > 0.0 else Scalar[dtype](0.0)

    var rgb = InlineArray[Scalar[dtype], COLOR_OUT](fill=0)
    for o in range(COLOR_OUT):
        var acc = mlp_weights[OFF_COLOR_BOUT + o]
        for i in range(COLOR_HIDDEN):
            acc += mlp_weights[OFF_COLOR_WOUT + o * COLOR_HIDDEN + i] * ch[i]
        rgb[o] = Scalar[dtype](1.0) / (Scalar[dtype](1.0) + exp(-acc))

    r_out = rgb[0]
    g_out = rgb[1]
    b_out = rgb[2]


def march_kernel(
    origins: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    directions: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    hash_tables: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    mlp_weights: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    occupancy: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    out_color: UnsafePointer[Scalar[dtype], MutAnyOrigin],
):
    var tid = thread_idx.x
    var idx = block_idx.x * block_dim.x + tid
    var ox = origins[idx * 3 + 0]
    var oy = origins[idx * 3 + 1]
    var oz = origins[idx * 3 + 2]
    var dx = directions[idx * 3 + 0]
    var dy = directions[idx * 3 + 1]
    var dz = directions[idx * 3 + 2]

    var inv_dx = 1.0 / dx if dx != 0.0 else Float32(1e8)
    var inv_dy = 1.0 / dy if dy != 0.0 else Float32(1e8)
    var inv_dz = 1.0 / dz if dz != 0.0 else Float32(1e8)

    var t0x = (AABB_LO_X - ox) * inv_dx
    var t1x = (AABB_HI_X - ox) * inv_dx
    var t0y = (AABB_LO_Y - oy) * inv_dy
    var t1y = (AABB_HI_Y - oy) * inv_dy
    var t0z = (AABB_LO_Z - oz) * inv_dz
    var t1z = (AABB_HI_Z - oz) * inv_dz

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

    for s in range(MAX_SAMPLES):
        if T < EPSILON:
            break
        var t = t_near + (Float32(s) + 0.5) * step
        var px = ox + dx * t
        var py = oy + dy * t
        var pz = oz + dz * t

        var nx = (px - AABB_LO_X) / AABB_SIZE
        var ny = (py - AABB_LO_Y) / AABB_SIZE
        var nz = (pz - AABB_LO_Z) / AABB_SIZE
        var gx = Int(nx * Float32(GRID_RES))
        var gy = Int(ny * Float32(GRID_RES))
        var gz = Int(nz * Float32(GRID_RES))
        gx = gx if gx < GRID_RES - 1 else GRID_RES - 1
        gy = gy if gy < GRID_RES - 1 else GRID_RES - 1
        gz = gz if gz < GRID_RES - 1 else GRID_RES - 1
        gx = gx if gx > 0 else 0
        gy = gy if gy > 0 else 0
        gz = gz if gz > 0 else 0
        if occupancy[gx * GRID_RES * GRID_RES + gy * GRID_RES + gz] < 0.5:
            continue

        var sigma: Scalar[dtype] = 0.0
        var r: Scalar[dtype] = 0.0
        var g: Scalar[dtype] = 0.0
        var b: Scalar[dtype] = 0.0
        evaluate(px, py, pz, dx, dy, dz, hash_tables, mlp_weights, sigma, r, g, b)

        var alpha = Float32(1.0) - exp(-sigma * step)
        var weight = T * alpha
        color_r += weight * r
        color_g += weight * g
        color_b += weight * b
        T *= Float32(1.0) - alpha

    out_color[idx * 3 + 0] = color_r
    out_color[idx * 3 + 1] = color_g
    out_color[idx * 3 + 2] = color_b


def main() raises:
    var origins_file = open("data/pipeline/ray_origins_flythrough.bin", "r")
    var origins_bytes = origins_file.read_bytes()
    var origins_host = origins_bytes.unsafe_ptr().bitcast[Scalar[dtype]]()

    var directions_file = open("data/pipeline/ray_directions_flythrough.bin", "r")
    var directions_bytes = directions_file.read_bytes()
    var directions_host = directions_bytes.unsafe_ptr().bitcast[Scalar[dtype]]()

    var hash_file = open("data/weights/own/hash_tables.bin", "r")
    var hash_bytes = hash_file.read_bytes()
    var hash_host = hash_bytes.unsafe_ptr().bitcast[Scalar[dtype]]()

    var mlp_file = open("data/weights/own/mlp_weights.bin", "r")
    var mlp_bytes = mlp_file.read_bytes()
    var mlp_host = mlp_bytes.unsafe_ptr().bitcast[Scalar[dtype]]()

    var occupancy_file = open("data/weights/own/occupancy_grid.bin", "r")
    var occupancy_bytes = occupancy_file.read_bytes()
    var occupancy_host = occupancy_bytes.unsafe_ptr().bitcast[Scalar[dtype]]()

    comptime N_HASH_FLOATS = N_LEVELS * LEVEL_STRIDE

    with DeviceContext(api="metal") as ctx:
        var origins_buf = ctx.enqueue_create_buffer[dtype](N_RAYS * 3)
        var directions_buf = ctx.enqueue_create_buffer[dtype](N_RAYS * 3)
        var hash_buf = ctx.enqueue_create_buffer[dtype](N_HASH_FLOATS)
        var mlp_buf = ctx.enqueue_create_buffer[dtype](TOTAL_MLP_WEIGHTS)
        var occupancy_buf = ctx.enqueue_create_buffer[dtype](GRID_SIZE)
        var color_buf = ctx.enqueue_create_buffer[dtype](N_RAYS * 3)

        with origins_buf.map_to_host() as h:
            for i in range(N_RAYS * 3):
                h[i] = origins_host[i]
        with directions_buf.map_to_host() as h:
            for i in range(N_RAYS * 3):
                h[i] = directions_host[i]
        with hash_buf.map_to_host() as h:
            for i in range(N_HASH_FLOATS):
                h[i] = hash_host[i]
        with mlp_buf.map_to_host() as h:
            for i in range(TOTAL_MLP_WEIGHTS):
                h[i] = mlp_host[i]
        with occupancy_buf.map_to_host() as h:
            for i in range(GRID_SIZE):
                h[i] = occupancy_host[i]

        var t0 = perf_counter_ns()
        ctx.enqueue_function[march_kernel](
            origins_buf, directions_buf, hash_buf, mlp_buf, occupancy_buf, color_buf,
            grid_dim=GROUPS, block_dim=THREADS_PER_GROUP,
        )
        ctx.synchronize()
        var t1 = perf_counter_ns()

        var mean_s = Float64(t1 - t0) / 1.0e9
        print("MEAN_TIME_S_ALL_FRAMES", mean_s)
        print("MEAN_TIME_S_PER_FRAME", mean_s / Float64(N_FRAMES))

        with color_buf.map_to_host() as color_h:
            var out_file = open("data/pipeline/color_flythrough.bin", "w")
            var out_bytes = List[UInt8](capacity=N_RAYS * 3 * 4)
            var src_ptr = color_h.unsafe_ptr().bitcast[UInt8]()
            for i in range(N_RAYS * 3 * 4):
                out_bytes.append(src_ptr[i])
            out_file.write_bytes(Span(out_bytes))
