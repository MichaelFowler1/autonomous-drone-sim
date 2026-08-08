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

import numpy as np
import pybullet as p

import config as C
from fake_colosseum import (CENTRES, PYBULLET_CORNERS, SKY, FakeClient, Pose,
                            Quaternionr, Vector3r, analytic_planar_depth,
                            camera_from_yaw_pitch, install_fake_airsim)

LIVE = "--live" in sys.argv

WALL_DISTANCE = 5.0        # m, camera to wall along the optical axis
TOL_M = 0.02               # m, agreement tolerance facing the wall square-on
TOL_OBLIQUE_M = 0.06       # m, allows for the half-pixel sampling difference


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
    fake = FakeClient(plane_point_ned=[WALL_DISTANCE, 0.0, 0.0],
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
    broken = Pose(Vector3r(*eye_b),
                   Quaternionr(*CB.rotation_to_quaternion(
                       CB.basis_to_rotation(fwd_b, up_b, right_b))))
    d_broken = fake.depth_for_pose(broken)
    m = np.isfinite(d_broken) & (d_broken < C.CAM_FAR)
    gap = float(np.abs(d_broken[m] - exact_centres[m]).max()) if m.any() else np.inf
    check("skipping the NED flip changes the depth field a lot", gap > 0.1,
          f"max deviation {gap:.3f} m -- the stand-in is not just echoing "
          "whatever pose it is handed")

    # 3. Sanity: the stand-in genuinely depends on the pose it receives.
    #    The pose given is the AIRFRAME's; the camera is mounted
    #    COLOSSEUM_CAM_OFFSET ahead of it, so place the body back by that much
    #    to put the camera exactly 1 m off the wall. Getting 1 m back proves
    #    the mount is modelled on both sides rather than cancelling by luck.
    body_x = WALL_DISTANCE - 1.0 - C.COLOSSEUM_CAM_OFFSET
    far_pose = Pose(Vector3r(body_x, 0.0, -2.0), Quaternionr(0, 0, 0, 1))
    d_far = fake.depth_for_pose(far_pose)
    check("moving the camera moves the wall",
          abs(float(np.median(centre_patch(d_far))) - 1.0) < TOL_M,
          f"body at {body_x:.1f} m puts the camera 1.0 m out; reads "
          f"{float(np.median(centre_patch(d_far))):.4f} m")

col.close()
p.disconnect(cid)

print()
if fails:
    raise SystemExit(f"DEPTH AGREEMENT FAILED: {fails}")
print("ALL DEPTH AGREEMENT TESTS PASSED")
