"""Coordinate-frame conversion between this sim (z-up) and Colosseum (NED).

Needs no renderer and no Unreal install -- the conversion is pure maths, which
is exactly why it lives in its own functions. A sign error here does not crash
anything; it quietly mirrors the occupancy grid or flips it upside down, and
you only notice a hundred lines downstream. So pin it here.
"""
import numpy as np

import camera_backends as CB
from camera_backends import (basis_to_rotation, ned_pose_to_sim_basis,
                             ned_to_sim_position, quaternion_to_rotation,
                             rotation_to_basis, rotation_to_quaternion,
                             sim_basis_to_ned_pose, sim_to_ned_position,
                             sim_to_ned_rotation)

fails = []


def check(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"   {detail}" if detail else ""))
    if not cond:
        fails.append(name)


def rand_rotation(rng):
    """A uniformly random rotation matrix, via QR of a Gaussian matrix."""
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q


print("=== axis conventions ===")
# The sim is x forward, y LEFT, z UP. NED is x north, y EAST, z DOWN.
check("x (forward/north) is preserved",
      np.allclose(sim_to_ned_position([1, 0, 0]), [1, 0, 0]),
      f"sim +x -> ned {sim_to_ned_position([1, 0, 0])}")
check("y flips: sim left -> ned east(right)",
      np.allclose(sim_to_ned_position([0, 1, 0]), [0, -1, 0]),
      f"sim +y -> ned {sim_to_ned_position([0, 1, 0])}")
check("z flips: sim up -> ned down",
      np.allclose(sim_to_ned_position([0, 0, 1]), [0, 0, -1]),
      f"sim +z -> ned {sim_to_ned_position([0, 0, 1])}")
check("2 m altitude becomes -2 in NED",
      np.isclose(sim_to_ned_position([3.0, 4.0, 2.0])[2], -2.0))

print("\n=== the flip is a proper rotation ===")
F = CB._FLIP
check("orthogonal", np.allclose(F @ F.T, np.eye(3)))
check("determinant +1 (no handedness change)", np.isclose(np.linalg.det(F), 1.0),
      f"det = {np.linalg.det(F):+.6f}")
check("self-inverse", np.allclose(F @ F, np.eye(3)))

print("\n=== basis <-> rotation matrix ===")
# camera_basis() builds right = cross(fwd, up), so body y = -right.
fwd, up = np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
right = np.cross(fwd, up)
R = basis_to_rotation(fwd, up, right)
check("identity pose gives identity matrix", np.allclose(R, np.eye(3)),
      f"right = {right} (expect [0,-1,0])")
f2, u2, r2 = rotation_to_basis(R)
check("basis -> R -> basis round-trips",
      np.allclose(f2, fwd) and np.allclose(u2, up) and np.allclose(r2, right))

print("\n=== quaternion <-> rotation matrix ===")
rng = np.random.default_rng(11)
worst = 0.0
for _ in range(500):
    R = rand_rotation(rng)
    back = quaternion_to_rotation(rotation_to_quaternion(R))
    worst = max(worst, float(np.abs(back - R).max()))
check("500 random rotations round-trip", worst < 1e-9,
      f"worst element error {worst:.3e}")

# Near-180-degree rotations are where a naive quaternion conversion blows up,
# and the NED flip lands us right next to them.
worst_180 = 0.0
for axis in np.eye(3):
    for ang in (np.pi - 1e-7, np.pi, np.pi + 1e-7):
        K = np.array([[0, -axis[2], axis[1]],
                      [axis[2], 0, -axis[0]],
                      [-axis[1], axis[0], 0]])
        R = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)
        back = quaternion_to_rotation(rotation_to_quaternion(R))
        worst_180 = max(worst_180, float(np.abs(back - R).max()))
check("180-degree rotations round-trip", worst_180 < 1e-6,
      f"worst element error {worst_180:.3e}")

print("\n=== full pose round-trip: sim -> NED -> sim ===")
rng = np.random.default_rng(7)
worst_pos = worst_dir = 0.0
for _ in range(1000):
    eye = rng.uniform(-30, 30, size=3)
    R = rand_rotation(rng)
    fwd, up, right = rotation_to_basis(R)

    pos_ned, quat_ned = sim_basis_to_ned_pose(eye, fwd, up, right)
    eye2, fwd2, up2, right2 = ned_pose_to_sim_basis(pos_ned, quat_ned)

    worst_pos = max(worst_pos, float(np.abs(eye2 - eye).max()))
    worst_dir = max(worst_dir, float(max(np.abs(fwd2 - fwd).max(),
                                         np.abs(up2 - up).max(),
                                         np.abs(right2 - right).max())))
check("1000 random poses return unchanged", worst_pos < 1e-9 and worst_dir < 1e-9,
      f"worst position {worst_pos:.3e} m, worst direction {worst_dir:.3e}")

print("\n=== round-trip with a non-zero origin offset ===")
off = np.array([12.0, -5.0, 1.5])
eye = np.array([3.0, 4.0, 2.0])
R = rand_rotation(np.random.default_rng(3))
fwd, up, right = rotation_to_basis(R)
pos_ned, quat_ned = sim_basis_to_ned_pose(eye, fwd, up, right, off)
eye2, _, _, _ = ned_pose_to_sim_basis(pos_ned, quat_ned, off)
check("offset cancels on the way back", np.allclose(eye2, eye),
      f"{eye} -> ned {np.round(pos_ned, 3)} -> {np.round(eye2, 6)}")

print("\n=== orientation survives the trip (a real camera pose) ===")
# Level flight, yawed 90 deg, camera pitched 8 deg down: the actual thing
# camera_basis() produces in flight.
import config as C

yaw = np.deg2rad(90.0)
Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0],
               [np.sin(yaw), np.cos(yaw), 0],
               [0, 0, 1.0]])
cp, sp = np.cos(C.CAM_PITCH), np.sin(C.CAM_PITCH)
fwd = Rz @ np.array([cp, 0.0, sp])
up = Rz @ np.array([-sp, 0.0, cp])
right = np.cross(fwd, up)
eye = np.array([2.0, -3.0, 2.0])

pos_ned, quat_ned = sim_basis_to_ned_pose(eye, fwd, up, right)
eye2, fwd2, up2, right2 = ned_pose_to_sim_basis(pos_ned, quat_ned)
check("camera pose round-trips",
      np.allclose(eye2, eye) and np.allclose(fwd2, fwd) and
      np.allclose(up2, up) and np.allclose(right2, right))
check("a downward-pitched camera stays downward in NED",
      sim_to_ned_position(fwd)[2] > 0,
      f"sim fwd z = {fwd[2]:+.4f} (down is negative) -> "
      f"ned fwd z = {sim_to_ned_position(fwd)[2]:+.4f} (down is positive)")
check("sim yaw +90 reads as NED heading -90",
      np.isclose(np.rad2deg(np.arctan2(sim_to_ned_position(fwd)[1],
                                       sim_to_ned_position(fwd)[0])), -90.0,
                 atol=1e-6),
      "sim yaw is counter-clockwise about +z up; NED yaw is clockwise about "
      "+z down, so the sign flips")

print("\n=== rotations compose correctly through the flip ===")
rng = np.random.default_rng(21)
worst = 0.0
for _ in range(200):
    A, B = rand_rotation(rng), rand_rotation(rng)
    lhs = sim_to_ned_rotation(A @ B)
    rhs = sim_to_ned_rotation(A) @ sim_to_ned_rotation(B)
    worst = max(worst, float(np.abs(lhs - rhs).max()))
check("F(AB) == F(A)F(B)", worst < 1e-9, f"worst element error {worst:.3e}")

print("\n=== a point seen by the camera lands in the same place ===")
# The end-to-end statement that matters: take a world point, express it in the
# camera frame in sim, and in the camera frame in NED. Both should agree
# after flipping, otherwise mapping.py would trace rays into the wrong cells.
rng = np.random.default_rng(5)
worst = 0.0
for _ in range(500):
    eye = rng.uniform(-20, 20, size=3)
    R = rand_rotation(rng)
    fwd, up, right = rotation_to_basis(R)
    pt = rng.uniform(-20, 20, size=3)

    local_sim = R.T @ (pt - eye)
    pos_ned, quat_ned = sim_basis_to_ned_pose(eye, fwd, up, right)
    R_ned = quaternion_to_rotation(quat_ned)
    local_ned = R_ned.T @ (sim_to_ned_position(pt) - pos_ned)

    # local_ned is the same vector in the flipped body frame
    worst = max(worst, float(np.abs(local_ned - sim_to_ned_position(local_sim)).max()))
check("camera-relative geometry is preserved", worst < 1e-9,
      f"worst error {worst:.3e} m")

print()
if fails:
    raise SystemExit(f"FRAME TESTS FAILED: {fails}")
print("ALL FRAME TESTS PASSED")
