"""Do both camera backends report the same metres for the same wall?

This is the test that says the swap actually worked. PyBullet hands back a
non-linear OpenGL depth buffer that has to be linearised by hand; Colosseum's
DepthPlanar is already planar metres. Linearise that a second time and the
numbers come out garbage -- but garbage that still *looks* like a depth image,
so the drone would just quietly fly into things.

Running the real thing needs Unreal up. So by default the Colosseum side talks
to a stand-in RPC server that returns exactly what Colosseum returns over the
wire: a float array of planar metres, and BGR bytes for the scene. Everything
on this side of the socket is the real ColosseumCamera -- pose conversion,
decode, frame plumbing. The geometry it renders is computed analytically in
NED by code that never touches camera_backends, so a sign error in the
sim->NED conversion shows up as a wall in the wrong place instead of
cancelling out. The last section proves that by breaking the conversion on
purpose and checking the test notices.

    python test_depth_agreement.py           # against the stand-in server
    python test_depth_agreement.py --live    # against a real UE5 session

Under --live nothing is stubbed: point it at a running Colosseum level with a
flat wall WALL_DISTANCE metres in front of the player start.

------------------------------------------------- a note on the half pixel

The two renderers do not sample pixels at the same place. Unreal (and
mapping.py, and safety.py) treat a ray as leaving the pixel *centre*. PyBullet's
TINY_RENDERER samples half a pixel off that, at (col, row+1) where the centre
would be (col+0.5, row+0.5). Facing a wall square-on this cancels; on an
oblique wall it does not, and it is worth hundreds of millimetres at steep
angles. It is a pre-existing property of the PyBullet path, not something the
Colosseum swap introduced, and it is smaller than one 0.25 m map cell at the
obliquities the drone actually flies. Measured and pinned below so it can't
drift.
"""
import sys
import types

import numpy as np
import pybullet as p

import config as C

LIVE = "--live" in sys.argv

WALL_DISTANCE = 5.0        # m, camera to wall along the optical axis
TOL_M = 0.02               # m, agreement tolerance facing the wall square-on
TOL_OBLIQUE_M = 0.06       # m, allows for the half-pixel sampling difference

# Where each renderer samples within a pixel, as an offset from the centre.
CENTRES = (0.0, 0.0)             # Unreal, mapping.py, safety.py
PYBULLET_CORNERS = (-0.5, +0.5)  # measured from TINY_RENDERER


# --------------------------------------------------------------- ray geometry
def pixel_rays(offset=CENTRES):
    """Per-pixel ray directions in the camera frame, matching mapping.py.

    Each ray has a forward component of exactly 1, so the parameter t along it
    *is* the planar depth (distance along the optical axis, not radial range).
    """
    dx, dy = offset
    tan_v = np.tan(np.deg2rad(C.CAM_FOV) / 2.0)
    tan_h = tan_v * (C.CAM_WIDTH / C.CAM_HEIGHT)
    cols = np.arange(C.CAM_WIDTH)
    rows = np.arange(C.CAM_HEIGHT)
    ndc_x = (2.0 * (cols + 0.5 + dx) / C.CAM_WIDTH - 1.0) * tan_h
    ndc_y = (1.0 - 2.0 * (rows + 0.5 + dy) / C.CAM_HEIGHT) * tan_v
    return ndc_x[None, :], ndc_y[:, None]


def quat_to_matrix_independent(q):
    """Quaternion (x,y,z,w) -> rotation matrix.

    Written out separately from camera_backends on purpose: this stands in for
    Unreal's own maths, and a test that reuses the code under test to check
    itself proves nothing.
    """
    x, y, z, w = [float(v) for v in q]
    return np.array([
        [w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z],
    ])


def analytic_planar_depth(eye, R, plane_point, plane_normal, offset=CENTRES):
    """Planar depth of a plane, per pixel, for a camera with body->world R.

    R's columns are the camera axes in the *same* frame as eye and the plane:
    column 0 forward, column 1 right, column 2 down (the AirSim body
    convention). Returns +inf where the ray misses or points away.
    """
    ndc_x, ndc_y = pixel_rays(offset)
    fwd, right, down = R[:, 0], R[:, 1], R[:, 2]
    up = -down
    d = (fwd[None, None, :]
         + ndc_x[:, :, None] * right[None, None, :]
         + ndc_y[:, :, None] * up[None, None, :])
    n = np.asarray(plane_normal, dtype=np.float64)
    num = float(np.dot(n, np.asarray(plane_point, dtype=np.float64)
                       - np.asarray(eye, dtype=np.float64)))
    den = d @ n
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(np.abs(den) > 1e-12, num / den, np.inf)
    return np.where(t > 0, t, np.inf)


def camera_from_yaw_pitch(yaw_deg, pitch_deg):
    """(fwd, up, right) in sim frame, same construction as camera_basis()."""
    yaw, pitch = np.deg2rad(yaw_deg), np.deg2rad(pitch_deg)
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    fwd = Rz @ np.array([cp, 0.0, sp])
    up = Rz @ np.array([-sp, 0.0, cp])
    return fwd, up, np.cross(fwd, up)


# ------------------------------------------------------- stand-in RPC server
class _Vector3r(object):
    def __init__(self, x_val=0.0, y_val=0.0, z_val=0.0):
        self.x_val, self.y_val, self.z_val = x_val, y_val, z_val


class _Quaternionr(object):
    def __init__(self, x_val=0.0, y_val=0.0, z_val=0.0, w_val=1.0):
        self.x_val, self.y_val, self.z_val, self.w_val = x_val, y_val, z_val, w_val


class _Pose(object):
    def __init__(self, position_val=None, orientation_val=None):
        self.position = position_val or _Vector3r()
        self.orientation = orientation_val or _Quaternionr()


class _ImageRequest(object):
    def __init__(self, camera_name, image_type, pixels_as_float=False,
                 compress=True):
        self.camera_name = camera_name
        self.image_type = image_type
        self.pixels_as_float = pixels_as_float
        self.compress = compress


class _ImageType(object):
    Scene = 0
    DepthPlanar = 1
    DepthPerspective = 2


class _ImageResponse(object):
    pass


SKY = 1.0e5     # what Unreal reports where a ray hits nothing


class _FakeClient(object):
    """Pretends to be a Colosseum server holding one infinite wall.

    Works entirely in NED, from the pose handed to it over the "wire", using
    its own quaternion maths. It never imports camera_backends.
    """

    def __init__(self, plane_point_ned, plane_normal_ned):
        self.plane_point = np.asarray(plane_point_ned, dtype=np.float64)
        self.plane_normal = np.asarray(plane_normal_ned, dtype=np.float64)
        self.pose = None
        self.n_pose_calls = 0
        self.n_image_calls = 0

    def confirmConnection(self):
        return True

    def simSetVehiclePose(self, pose, ignore_collision, vehicle_name=''):
        self.pose = pose
        self.n_pose_calls += 1

    def depth_for_pose(self, pose):
        pos = np.array([pose.position.x_val, pose.position.y_val,
                        pose.position.z_val])
        q = (pose.orientation.x_val, pose.orientation.y_val,
             pose.orientation.z_val, pose.orientation.w_val)
        R = quat_to_matrix_independent(q)
        d = analytic_planar_depth(pos, R, self.plane_point, self.plane_normal,
                                  CENTRES)
        return np.where(np.isfinite(d), d, SKY).astype(np.float32)

    def simGetImages(self, requests, vehicle_name='', external=False):
        self.n_image_calls += 1
        depth = self.depth_for_pose(self.pose)
        out = []
        for req in requests:
            r = _ImageResponse()
            r.width, r.height = C.CAM_WIDTH, C.CAM_HEIGHT
            r.camera_name = req.camera_name
            r.image_type = req.image_type
            r.pixels_as_float = req.pixels_as_float
            r.compress = req.compress
            r.message = ""
            if req.image_type == _ImageType.DepthPlanar:
                # Planar METRES, exactly as Colosseum sends them.
                r.image_data_float = depth.ravel().tolist()
                r.image_data_uint8 = b""
            else:
                bgr = np.zeros((C.CAM_HEIGHT, C.CAM_WIDTH, 3), np.uint8)
                bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2] = 200, 100, 30
                r.image_data_uint8 = bgr.tobytes()
                r.image_data_float = []
            out.append(r)
        return out


def install_fake_airsim(client):
    mod = types.ModuleType("airsim")
    mod.Vector3r = _Vector3r
    mod.Quaternionr = _Quaternionr
    mod.Pose = _Pose
    mod.ImageRequest = _ImageRequest
    mod.ImageType = _ImageType
    mod.MultirotorClient = lambda *a, **k: client
    sys.modules["airsim"] = mod
    return mod


# ---------------------------------------------------------------------- test
fails = []


def check(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"   {detail}" if detail else ""))
    if not cond:
        fails.append(name)


def centre_patch(a, frac=0.15):
    h, w = a.shape
    r0, r1 = int(h * (0.5 - frac)), int(h * (0.5 + frac))
    c0, c1 = int(w * (0.5 - frac)), int(w * (0.5 + frac))
    return a[r0:r1, c0:c1]


import camera_backends as CB   # noqa: E402  (after the fake may be installed)

print(f"wall at {WALL_DISTANCE:.2f} m, camera {C.CAM_WIDTH}x{C.CAM_HEIGHT}, "
      f"vertical FOV {C.CAM_FOV} deg, near/far {C.CAM_NEAR}/{C.CAM_FAR} m")
print(f"Colosseum horizontal FOV for settings.json: "
      f"{CB.colosseum_horizontal_fov():.3f} deg\n")

# ---------------------------------------------------------------- pybullet
print("=== pybullet backend ===")
cid = p.connect(p.DIRECT)
p.setGravity(0, 0, -C.GRAVITY, physicsClientId=cid)

# A wall filling the view, its near face exactly at x = WALL_DISTANCE.
THICK = 0.5
wall_col = p.createCollisionShape(
    p.GEOM_BOX, halfExtents=[THICK / 2, 40, 40], physicsClientId=cid)
wall_vis = p.createVisualShape(
    p.GEOM_BOX, halfExtents=[THICK / 2, 40, 40],
    rgbaColor=[0.55, 0.55, 0.6, 1], physicsClientId=cid)
p.createMultiBody(0, wall_col, wall_vis,
                  basePosition=[WALL_DISTANCE + THICK / 2, 0, 0],
                  physicsClientId=cid)

pyb = CB.PyBulletCamera(cid)

eye_a = np.array([0.0, 0.0, 2.0])
fwd_a, up_a, right_a = camera_from_yaw_pitch(0.0, 0.0)
pyb_a = pyb.render(eye_a, fwd_a, up_a, right_a).depth

check("depth dtype is float32", pyb_a.dtype == np.float32, str(pyb_a.dtype))
check("depth shape matches config", pyb_a.shape == (C.CAM_HEIGHT, C.CAM_WIDTH),
      str(pyb_a.shape))
mid = float(np.median(centre_patch(pyb_a)))
check("perpendicular wall reads its true distance",
      abs(mid - WALL_DISTANCE) < TOL_M,
      f"median centre depth {mid:.4f} m, expected {WALL_DISTANCE:.4f} m")

# Planar, not radial: a flat perpendicular wall must read the SAME depth at the
# edges as at the centre. Radial range would grow toward the corners.
edge = float(np.median(pyb_a[C.CAM_HEIGHT // 2, :6]))
radial = WALL_DISTANCE / np.cos(np.deg2rad(CB.colosseum_horizontal_fov() / 2))
check("depth is planar, not radial", abs(edge - WALL_DISTANCE) < TOL_M,
      f"edge {edge:.4f} m vs centre {mid:.4f} m (radial would read ~{radial:.3f} m)")

# ---------------------------------------------------------------- colosseum
print("\n=== colosseum backend ===")
if LIVE:
    print("  --live: talking to a real Colosseum/UE5 session")
    col = CB.ColosseumCamera(async_render=False)
    fake = None
else:
    # The sim plane x = WALL_DISTANCE with its normal pointing back at the
    # camera, written in NED by hand (negate y and z; here only x is non-zero).
    fake = _FakeClient(plane_point_ned=[WALL_DISTANCE, 0.0, 0.0],
                       plane_normal_ned=[-1.0, 0.0, 0.0])
    install_fake_airsim(fake)
    col = CB.ColosseumCamera(async_render=False)
    print("  using the stand-in RPC server (no Unreal needed)")

frame_c = col.render(eye_a, fwd_a, up_a, right_a)
col_a = frame_c.depth

check("depth dtype is float32", col_a.dtype == np.float32, str(col_a.dtype))
check("depth shape matches config", col_a.shape == (C.CAM_HEIGHT, C.CAM_WIDTH),
      str(col_a.shape))
mid_c = float(np.median(centre_patch(col_a)))
check("perpendicular wall reads its true distance",
      abs(mid_c - WALL_DISTANCE) < TOL_M,
      f"median centre depth {mid_c:.4f} m, expected {WALL_DISTANCE:.4f} m")
if not LIVE:
    check("rgb comes back as RGB, not BGR",
          tuple(int(v) for v in frame_c.rgb[0, 0]) == (30, 100, 200),
          f"corner pixel {tuple(int(v) for v in frame_c.rgb[0, 0])} "
          "(stand-in sends BGR 200,100,30)")
    check("the pose really was mirrored over RPC", fake.n_pose_calls >= 1,
          f"{fake.n_pose_calls} simSetVehiclePose, "
          f"{fake.n_image_calls} simGetImages")

# ------------------------------------------------- THE agreement (square-on)
print("\n=== agreement: known-distance wall, both backends ===")
d = np.abs(centre_patch(pyb_a) - centre_patch(col_a))
print(f"  pybullet  median {np.median(centre_patch(pyb_a)):8.4f} m")
print(f"  colosseum median {np.median(centre_patch(col_a)):8.4f} m")
print(f"  max |difference| over the centre patch: {d.max() * 1000:.4f} mm")
check("both backends agree on the wall distance", float(d.max()) < TOL_M,
      f"max difference {d.max() * 1000:.4f} mm (tolerance {TOL_M * 1000:.0f} mm)")

# --------------------------------------------- agreement, oblique + off-origin
# A y- or z-sign error in the pose conversion changes the per-pixel depth field
# here, so this is what makes the stand-in server a real check on the frame
# maths rather than a mirror of it.
print("\n=== agreement: yawed and pitched camera, off-origin ===")
eye_b = np.array([0.6, -1.1, 2.4])
fwd_b, up_b, right_b = camera_from_yaw_pitch(17.0, -8.0)
pyb_b = pyb.render(eye_b, fwd_b, up_b, right_b).depth
col_b = col.render(eye_b, fwd_b, up_b, right_b).depth

valid = (pyb_b < C.CAM_FAR * 0.98) & (col_b < C.CAM_FAR * 0.98)
diff = np.abs(pyb_b[valid] - col_b[valid])
print(f"  {valid.sum()} of {valid.size} pixels see the wall, "
      f"depth {pyb_b[valid].min():.3f} .. {pyb_b[valid].max():.3f} m")
print(f"  max |difference| {diff.max() * 1000:.3f} mm, "
      f"median {np.median(diff) * 1000:.3f} mm")
check("both backends agree across the whole image",
      float(diff.max()) < TOL_OBLIQUE_M,
      f"max difference {diff.max() * 1000:.3f} mm "
      f"(tolerance {TOL_OBLIQUE_M * 1000:.0f} mm, covers the half pixel)")

# ------------------------------------ each renderer against its own closed form
# "They agree" must not be allowed to mean "both wrong the same way".
print("\n=== each backend vs the closed-form answer ===")
R_b = np.column_stack([fwd_b, right_b, -up_b])       # fwd / right / down
exact_centres = analytic_planar_depth(eye_b, R_b, [WALL_DISTANCE, 0, 0],
                                      [-1.0, 0, 0], CENTRES)
exact_corners = analytic_planar_depth(eye_b, R_b, [WALL_DISTANCE, 0, 0],
                                      [-1.0, 0, 0], PYBULLET_CORNERS)
ok = valid & np.isfinite(exact_centres) & np.isfinite(exact_corners)
err_c = np.abs(col_b[ok] - exact_centres[ok])
err_p = np.abs(pyb_b[ok] - exact_corners[ok])
print(f"  colosseum vs closed form (pixel centres): max {err_c.max() * 1000:.4f} mm")
print(f"  pybullet  vs closed form (pixel corners): max {err_p.max() * 1000:.4f} mm")
check("colosseum matches the closed-form depth", float(err_c.max()) < 0.001)
check("pybullet matches the closed-form depth", float(err_p.max()) < 0.002)

# ------------------------------------------------ the half-pixel offset itself
print("\n=== pybullet's half-pixel sampling offset ===")
print("  (pre-existing in the pybullet path; mapping.py assumes pixel centres)")
print(f"  {'obliquity':>10} {'centres err':>13} {'corners err':>13}")
worst_corner = 0.0
for yaw_deg in (0.0, 5.0, 17.0, 33.0):
    f_, u_, r_ = camera_from_yaw_pitch(yaw_deg, -8.0)
    dd = pyb.render(eye_b, f_, u_, r_).depth
    R_ = np.column_stack([f_, r_, -u_])
    m = dd < C.CAM_FAR * 0.98
    e_cen = analytic_planar_depth(eye_b, R_, [WALL_DISTANCE, 0, 0],
                                  [-1.0, 0, 0], CENTRES)
    e_cor = analytic_planar_depth(eye_b, R_, [WALL_DISTANCE, 0, 0],
                                  [-1.0, 0, 0], PYBULLET_CORNERS)
    m = m & np.isfinite(e_cen) & np.isfinite(e_cor)
    a = float(np.abs(dd[m] - e_cen[m]).max())
    b = float(np.abs(dd[m] - e_cor[m]).max())
    worst_corner = max(worst_corner, b)
    print(f"  {yaw_deg:>8.0f} deg {a * 1000:>10.3f} mm {b * 1000:>10.3f} mm")
check("the corner model explains it at every obliquity", worst_corner < 0.002,
      f"worst residual {worst_corner * 1000:.3f} mm, so the discrepancy is "
      "purely sub-pixel sampling and nothing to do with units or frames")

# ------------------------------------------------------------ far plane
print("\n=== no-hit behaviour ===")
# Unreal's "sky" value has to be clamped like PyBullet's far plane, or
# safety.py's `< CAM_FAR * 0.98` test behaves differently per backend.
fwd_s, up_s, right_s = camera_from_yaw_pitch(180.0, 0.0)
sky_p = pyb.render(eye_a, fwd_s, up_s, right_s).depth
sky_c = col.render(eye_a, fwd_s, up_s, right_s).depth
print(f"  pybullet  {sky_p.min():.3f} .. {sky_p.max():.3f} m")
print(f"  colosseum {sky_c.min():.3f} .. {sky_c.max():.3f} m")
check("pybullet saturates at CAM_FAR",
      abs(float(sky_p.max()) - C.CAM_FAR) < 1e-3)
check("colosseum clamps its sky value to CAM_FAR too",
      abs(float(sky_c.max()) - C.CAM_FAR) < 1e-3,
      f"raw stand-in sky value is {SKY:.0f} m")

# ------------------------------------------------- does this test have teeth?
print("\n=== mutations: the bugs this test exists to catch ===")

# 1. Linearising DepthPlanar as if it were an OpenGL buffer.
near, far = C.CAM_NEAR, C.CAM_FAR
double = far * near / (far - (far - near) * float(WALL_DISTANCE))
check("double-converted depth is nowhere near the truth",
      abs(double - WALL_DISTANCE) > 1.0,
      f"linearising {WALL_DISTANCE:.1f} m again gives {double:.4f} m")

if not LIVE:
    # 2. A pose conversion that forgets the NED flip. If the round trip were
    #    self-consistent-but-wrong, this would still read 5 m; it must not.
    broken = _Pose(_Vector3r(*eye_b),
                   _Quaternionr(*CB.rotation_to_quaternion(
                       CB.basis_to_rotation(fwd_b, up_b, right_b))))
    d_broken = fake.depth_for_pose(broken)
    m = np.isfinite(d_broken) & (d_broken < C.CAM_FAR)
    gap = float(np.abs(d_broken[m] - exact_centres[m]).max()) if m.any() else np.inf
    check("skipping the NED flip changes the depth field a lot", gap > 0.1,
          f"max deviation {gap:.3f} m -- the stand-in is not just echoing "
          "whatever pose it is handed")

    # 3. Sanity: the stand-in genuinely depends on the pose it receives.
    far_pose = _Pose(_Vector3r(WALL_DISTANCE - 1.0, 0.0, -2.0), _Quaternionr(0, 0, 0, 1))
    d_far = fake.depth_for_pose(far_pose)
    check("moving the camera moves the wall",
          abs(float(np.median(centre_patch(d_far))) - 1.0) < TOL_M,
          f"camera 1.0 m from the wall reads "
          f"{float(np.median(centre_patch(d_far))):.4f} m")

col.close()
p.disconnect(cid)

print()
if fails:
    raise SystemExit(f"DEPTH AGREEMENT FAILED: {fails}")
print("ALL DEPTH AGREEMENT TESTS PASSED")
