"""Generates a smooth turntable flythrough by interpolating the real
camera poses, and writes its rays to data/pipeline/ for src/own_nerf.mojo.

The path passes exactly through the 17 captured poses (interpolated poses
render softer than captured ones - with 17 photos and azimuth gaps up to
44 deg the model has limited data between views, so staying on the
captured poses keeps the video as sharp as possible).

Turntable axis: the smallest-variance PCA direction of the camera
positions - the axis the cameras ring around. This is NOT the camera
"up": the capture is rolled 90 deg (EXIF orientation 6, phone held
sideways, never applied in training), so sensor-up is horizontal in the
real scene. The 90 deg roll is undone at output time in
save_flythrough_frames.py. Note the cameras orbit the FIGURINE, which
sits ~2 units below their centroid along this axis (nerfstudio centers
the camera cloud at the origin, not the object - see
training/dataset.py's scene-box comment), so radius/height measured
around the PCA axis vary per pose; the spline below handles that.

What makes the motion smooth: poses are ordered by azimuth around the
axis, positions are decomposed into cylindrical coordinates whose
radius/height (and the orientation basis) are interpolated with a C1
cubic Hermite (Catmull-Rom) spline through the real poses, and the output
frames are placed at equal ARC LENGTH along that path so the camera
translates the same distance every frame.

The sweep goes ONE WAY from the first to the last azimuth-ordered pose
(never crossing the unphotographed gap); encode_video.py mirrors this
forward pass into a seamless back-and-forth loop, so only the one-way
frames need rendering.

Writes data/pipeline/ray_origins_flythrough.bin /
ray_directions_flythrough.bin.
"""

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "training"))
from cameras import generate_rays, load_camera  # noqa: E402

DATA_DIR = REPO_ROOT / "data" / "pipeline"

FRAME_WIDTH = 300
FRAME_HEIGHT = 225
N_KEYFRAMES = 17
# One-way frames along the covered azimuth arc. Must be a multiple of 16 (so
# N_OUT_FRAMES*300*225 divides evenly into 64-thread groups) AND must match
# comptime N_FRAMES in src/own_nerf.mojo. Raise both together for smoother
# motion.
N_OUT_FRAMES = 160


def turntable_axis(positions):
    """Smallest-variance PCA direction of the camera positions - the axis
    the cameras ring around (a ring is wide in its plane, thin along its
    axis)."""
    rel = positions - positions.mean(axis=0)
    _, _, vt = np.linalg.svd(rel)
    return vt[2] / np.linalg.norm(vt[2])


def hermite_interp(xs, ys, xq):
    """C1 cubic Hermite (Catmull-Rom) interpolation through the knots
    (xs, ys), evaluated at query points xq. xs must be strictly increasing;
    ys is (K,) or (K, D). Interior tangents are the centred finite
    difference (the standard Catmull-Rom tangent, non-uniform-knot aware),
    endpoints use a one-sided slope. Queries outside [xs[0], xs[-1]] clamp to
    the endpoint value. Passes exactly through every knot, with no velocity
    discontinuity at the knots."""
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    scalar_y = ys.ndim == 1
    if scalar_y:
        ys = ys[:, None]
    k = len(xs)

    seg = np.diff(ys, axis=0) / np.diff(xs)[:, None]  # (k-1, D) segment slopes
    m = np.empty_like(ys)
    m[0] = seg[0]
    m[-1] = seg[-1]
    if k > 2:
        # centred difference tangent at interior knots
        m[1:-1] = (ys[2:] - ys[:-2]) / (xs[2:] - xs[:-2])[:, None]

    xq = np.atleast_1d(np.asarray(xq, dtype=np.float64))
    i = np.clip(np.searchsorted(xs, xq) - 1, 0, k - 2)
    x0 = xs[i]
    x1 = xs[i + 1]
    h = (x1 - x0)[:, None]
    t = ((xq - x0) / (x1 - x0))[:, None]
    t2 = t * t
    t3 = t2 * t

    # Hermite basis; tangents scaled by the interval so t runs over [0, 1]
    out = (
        (2 * t3 - 3 * t2 + 1) * ys[i]
        + (t3 - 2 * t2 + t) * (m[i] * h)
        + (-2 * t3 + 3 * t2) * ys[i + 1]
        + (t3 - t2) * (m[i + 1] * h)
    )
    out[xq <= xs[0]] = ys[0]
    out[xq >= xs[-1]] = ys[-1]
    return out[:, 0] if scalar_y else out


def main():
    c2ws = []
    fx = fy = cx = cy = None
    for i in range(N_KEYFRAMES):
        c2w, fx, fy, cx, cy = load_camera(i, target_width=FRAME_WIDTH)
        c2ws.append(c2w)

    positions = np.array([c2w[:, 3] for c2w in c2ws])
    center = positions.mean(axis=0)
    axis = turntable_axis(positions)

    # in-plane orthonormal basis (u, v) so azimuth is measured around the axis
    ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(axis, ref)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)

    rel = positions - center
    pu = rel @ u
    pv = rel @ v
    azimuth = np.arctan2(pv, pu)
    radius = np.hypot(pu, pv)  # distance from the turntable axis, in-plane
    height = rel @ axis  # offset along the turntable axis

    # order everything by azimuth; the sorted azimuths are then strictly
    # increasing over the covered arc (the unphotographed gap is the wrap
    # between the last and first, which the one-way sweep never crosses)
    order = np.argsort(azimuth)
    az_k = azimuth[order]
    rad_k = radius[order]
    hgt_k = height[order]
    # orientation basis columns of each real pose: right, up, back
    back_k = np.array([c2ws[i][:, 2] for i in order])
    up_k = np.array([c2ws[i][:, 1] for i in order])

    def positions_at(az_query):
        """Points on the C1 cylindrical path at the given azimuths."""
        rad = hermite_interp(az_k, rad_k, az_query)
        hgt = hermite_interp(az_k, hgt_k, az_query)
        return (
            center
            + rad[:, None]
            * (np.cos(az_query)[:, None] * u + np.sin(az_query)[:, None] * v)
            + hgt[:, None] * axis
        )

    # Choose the per-frame azimuths so the frames are equally spaced in ARC
    # LENGTH along the path (constant linear speed), not equally spaced in
    # azimuth. Densely sample the path, measure its cumulative length, then
    # invert that to find the azimuth of each equal-length step.
    az_dense = np.linspace(az_k[0], az_k[-1], 6000)
    pos_dense = positions_at(az_dense)
    seg_len = np.linalg.norm(np.diff(pos_dense, axis=0), axis=1)
    cum_len = np.concatenate([[0.0], np.cumsum(seg_len)])
    target_len = np.linspace(0.0, cum_len[-1], N_OUT_FRAMES)
    az_q = np.interp(target_len, cum_len, az_dense)

    rad_q = hermite_interp(az_k, rad_k, az_q)
    hgt_q = hermite_interp(az_k, hgt_k, az_q)
    back_q = hermite_interp(az_k, back_k, az_q)
    up_q = hermite_interp(az_k, up_k, az_q)

    all_origins = []
    all_directions = []
    for k in range(N_OUT_FRAMES):
        a = az_q[k]
        pos = center + rad_q[k] * (np.cos(a) * u + np.sin(a) * v) + hgt_q[k] * axis

        # re-orthonormalize the C1-interpolated basis (Gram-Schmidt off the
        # look direction) so it is a valid rotation again
        back = back_q[k] / np.linalg.norm(back_q[k])
        right = np.cross(up_q[k], back)
        right /= np.linalg.norm(right)
        up = np.cross(back, right)
        c2w = np.stack([right, up, back, pos], axis=1).astype(np.float32)

        origins, directions = generate_rays(
            c2w, fx, fy, cx, cy, width=FRAME_WIDTH, height=FRAME_HEIGHT
        )
        all_origins.append(origins)
        all_directions.append(directions)

    origins = np.concatenate(all_origins, axis=0)
    directions = np.concatenate(all_directions, axis=0)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    origins.tofile(DATA_DIR / "ray_origins_flythrough.bin")
    directions.tofile(DATA_DIR / "ray_directions_flythrough.bin")
    print(
        f"wrote {N_OUT_FRAMES} flythrough frames x {FRAME_WIDTH}x{FRAME_HEIGHT} rays to data/pipeline/"
    )
    print(
        f"turntable axis={axis.round(3)}, arc-length-uniform sweep "
        f"({np.degrees(az_k[-1] - az_k[0]):.1f} deg arc) C1-splined through "
        f"{len(order)} real poses"
    )


if __name__ == "__main__":
    main()
