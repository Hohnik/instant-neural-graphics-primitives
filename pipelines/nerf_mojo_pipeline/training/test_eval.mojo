"""Correctness check: evaluates density+color at 2 fixed points/directions
using OUR OWN trained model's exported weights (data/weights/own/*.bin),
matching training/eval_reference.py's test values exactly (same points,
same formulas) - no marching, no threadgroup caching, just a direct
single-block evaluation to validate the port before building the full
kernel.
"""
from std.memory import UnsafePointer
from std.gpu import block_dim, block_idx, thread_idx
from std.gpu.host import DeviceContext
from std.math import exp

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

comptime N_POINTS = 2


def hash_level(
    px: Scalar[dtype], py: Scalar[dtype], pz: Scalar[dtype],
    resolution: Int, level: Int,
    hash_tables: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    mut feat: InlineArray[Scalar[dtype], 32],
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


def eval_kernel(
    points: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    directions: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    hash_tables: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    mlp_weights: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    out_sigma: UnsafePointer[Scalar[dtype], MutAnyOrigin],
    out_rgb: UnsafePointer[Scalar[dtype], MutAnyOrigin],
):
    var idx = block_idx.x * block_dim.x + thread_idx.x
    var px_raw = points[idx * 3 + 0]
    var py_raw = points[idx * 3 + 1]
    var pz_raw = points[idx * 3 + 2]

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

    # density MLP: h1 = relu(W1 @ feat + b1)
    var h1 = InlineArray[Scalar[dtype], DENSITY_HIDDEN](fill=0)
    for o in range(DENSITY_HIDDEN):
        var acc = mlp_weights[OFF_DENSITY_B1 + o]
        for i in range(DENSITY_IN):
            acc += mlp_weights[OFF_DENSITY_W1 + o * DENSITY_IN + i] * feat[i]
        h1[o] = acc if acc > 0.0 else Scalar[dtype](0.0)

    # h2 = W2 @ h1 + b2 - the full 16-vector is the color net's geo input,
    # its first element doubling as the density logit (like instant-ngp)
    var geo_feat = InlineArray[Scalar[dtype], GEO_FEAT_DIM](fill=0)
    var density_raw: Scalar[dtype] = 0.0
    for o in range(DENSITY_OUT):
        var acc = mlp_weights[OFF_DENSITY_B2 + o]
        for i in range(DENSITY_HIDDEN):
            acc += mlp_weights[OFF_DENSITY_W2 + o * DENSITY_HIDDEN + i] * h1[i]
        geo_feat[o] = acc
        if o == 0:
            density_raw = acc

    var sigma = exp(density_raw - Scalar[dtype](1.0))
    if not valid:
        sigma = 0.0

    # SH degree-4 direction encoding
    var dx_dir = directions[idx * 3 + 0]
    var dy_dir = directions[idx * 3 + 1]
    var dz_dir = directions[idx * 3 + 2]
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

    for o in range(COLOR_OUT):
        var acc = mlp_weights[OFF_COLOR_BOUT + o]
        for i in range(COLOR_HIDDEN):
            acc += mlp_weights[OFF_COLOR_WOUT + o * COLOR_HIDDEN + i] * ch[i]
        var rgb_val = Scalar[dtype](1.0) / (Scalar[dtype](1.0) + exp(-acc))
        out_rgb[idx * 3 + o] = rgb_val

    out_sigma[idx] = sigma


def main() raises:
    var hash_file = open("data/weights/own/hash_tables.bin", "r")
    var hash_bytes = hash_file.read_bytes()
    var hash_host = hash_bytes.unsafe_ptr().bitcast[Scalar[dtype]]()

    var mlp_file = open("data/weights/own/mlp_weights.bin", "r")
    var mlp_bytes = mlp_file.read_bytes()
    var mlp_host = mlp_bytes.unsafe_ptr().bitcast[Scalar[dtype]]()

    comptime N_HASH_FLOATS = N_LEVELS * LEVEL_STRIDE

    with DeviceContext(api="metal") as ctx:
        var points_buf = ctx.enqueue_create_buffer[dtype](N_POINTS * 3)
        var directions_buf = ctx.enqueue_create_buffer[dtype](N_POINTS * 3)
        var hash_buf = ctx.enqueue_create_buffer[dtype](N_HASH_FLOATS)
        var mlp_buf = ctx.enqueue_create_buffer[dtype](TOTAL_MLP_WEIGHTS)
        var sigma_buf = ctx.enqueue_create_buffer[dtype](N_POINTS)
        var rgb_buf = ctx.enqueue_create_buffer[dtype](N_POINTS * 3)

        with points_buf.map_to_host() as h:
            h[0] = 0.1; h[1] = 0.0; h[2] = -1.9
            h[3] = -0.2; h[4] = 0.3; h[5] = -2.1
        with directions_buf.map_to_host() as h:
            h[0] = 0.0; h[1] = 0.0; h[2] = -1.0
            h[3] = 0.0; h[4] = 0.0; h[5] = -1.0
        with hash_buf.map_to_host() as h:
            for i in range(N_HASH_FLOATS):
                h[i] = hash_host[i]
        with mlp_buf.map_to_host() as h:
            for i in range(TOTAL_MLP_WEIGHTS):
                h[i] = mlp_host[i]

        ctx.enqueue_function[eval_kernel](
            points_buf, directions_buf, hash_buf, mlp_buf, sigma_buf, rgb_buf,
            grid_dim=1, block_dim=N_POINTS,
        )
        ctx.synchronize()

        with sigma_buf.map_to_host() as sigma_h, rgb_buf.map_to_host() as rgb_h:
            for i in range(N_POINTS):
                print(sigma_h[i], rgb_h[i * 3 + 0], rgb_h[i * 3 + 1], rgb_h[i * 3 + 2])
