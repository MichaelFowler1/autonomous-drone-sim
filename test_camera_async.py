"""The 240 Hz control loop must never wait on Unreal.

UE5 over RPC is far slower than the 10 Hz TINY_RENDERER manages. If a render
call blocked the control loop, the flight controller would degrade and the
collision-free guarantee would go with it. So ColosseumCamera renders on a
background thread and hands back the most recent completed frame.

This test stands in a deliberately slow "renderer" (50 ms a frame, roughly
what a real UE5 scene costs) and checks the control loop still runs free.
No Unreal and no GPU needed.
"""
import threading
import time

import numpy as np

import config as C
from fake_colosseum import FakeClient, camera_from_yaw_pitch, install_fake_airsim

RENDER_MS = 50.0          # pretend UE5 frame cost
CONTROL_BUDGET_MS = 1.0   # a render call must cost far less than one 240 Hz tick

fails = []


def check(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"   {detail}" if detail else ""))
    if not cond:
        fails.append(name)


class SlowClient(FakeClient):
    """A stand-in Colosseum that takes its time, like the real one."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.fail_next = False
        self.lock = threading.Lock()

    def simGetImages(self, requests, vehicle_name='', external=False):
        time.sleep(RENDER_MS / 1000.0)
        with self.lock:
            if self.fail_next:
                self.fail_next = False
                raise RuntimeError("simulated RPC drop")
        return super().simGetImages(requests, vehicle_name, external)


client = SlowClient(plane_point_ned=[5.0, 0.0, 0.0],
                    plane_normal_ned=[-1.0, 0.0, 0.0])
install_fake_airsim(client)

import camera_backends as CB   # noqa: E402  (needs the fake installed first)

cam = CB.ColosseumCamera(async_render=True)
print(f"stand-in renderer takes {RENDER_MS:.0f} ms a frame\n")

print("=== first frame ===")
eye = np.array([0.0, 0.0, 2.0])
fwd, up, right = camera_from_yaw_pitch(0.0, 0.0)
t0 = time.perf_counter()
first = cam.render(eye, fwd, up, right)
first_ms = (time.perf_counter() - t0) * 1000.0
print(f"  blocked {first_ms:.1f} ms")
check("the first frame is real, not fabricated",
      abs(float(np.median(first.depth)) - 5.0) < 0.02,
      f"median depth {float(np.median(first.depth)):.4f} m")
check("only the first call blocks, and it happens before arming",
      first_ms >= RENDER_MS * 0.8,
      "deliberate: better to wait once on the pad than invent a frame")
check("the render thread started", cam._thread is not None and cam._thread.is_alive())

print("\n=== the control loop does not block ===")
# 480 iterations is two seconds of 240 Hz control, against a 50 ms renderer.
N = 480
worst_ms = 0.0
total_ms = 0.0
for i in range(N):
    # sweep the pose so the thread always has new work
    f_, u_, r_ = camera_from_yaw_pitch(i * 0.05, -8.0)
    t0 = time.perf_counter()
    frame = cam.render(eye, f_, u_, r_)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    worst_ms = max(worst_ms, dt_ms)
    total_ms += dt_ms
print(f"  {N} render calls, {total_ms:.1f} ms in render() altogether")
print(f"  worst single call {worst_ms:.4f} ms, mean {total_ms / N:.4f} ms")
check("no single call costs a control tick", worst_ms < CONTROL_BUDGET_MS,
      f"worst {worst_ms:.4f} ms (budget {CONTROL_BUDGET_MS:.1f} ms, "
      f"one 240 Hz tick is {1000.0 / C.SIM_HZ:.2f} ms)")
check("the whole loop costs less than a single render",
      total_ms < RENDER_MS,
      f"{N} calls took {total_ms:.1f} ms vs {RENDER_MS:.0f} ms for one frame")

print("\n=== frames really do keep arriving ===")
n0 = cam.stats()["frames"]
time.sleep(RENDER_MS / 1000.0 * 4)
cam.render(eye, fwd, up, right)
n1 = cam.stats()["frames"]
print(f"  {n0} -> {n1} frames rendered")
check("the background thread is producing frames", n1 > n0)

print("\n=== a stale frame carries the pose it was rendered from ===")
# This is what stops the occupancy grid smearing: the mapper has to use
# frame.basis, not the drone's current pose.
f_new, u_new, r_new = camera_from_yaw_pitch(90.0, 0.0)
frame = cam.render(eye, f_new, u_new, r_new)
same_as_requested = np.allclose(frame.fwd, f_new)
print(f"  requested fwd {np.round(f_new, 3)}")
print(f"  frame's  fwd {np.round(frame.fwd, 3)}")
check("the returned frame reports its own pose, not the requested one",
      not same_as_requested,
      "so drone.frame_basis() is what mapping must use")
check("that pose is a real orientation",
      abs(float(np.linalg.norm(frame.fwd)) - 1.0) < 1e-9)

print("\n=== staleness stays bounded ===")
stale = cam.stats()["stale_s"]
print(f"  newest frame is {stale * 1000:.1f} ms old")
check("frames stay fresher than a few render cycles",
      stale < RENDER_MS / 1000.0 * 5,
      f"{stale * 1000:.1f} ms")

print("\n=== a dropped RPC does not take the flight down ===")
# Point back at the wall and let a good frame land, so we can tell the
# difference between "kept the last good frame" and "returned junk".
cam.render(eye, fwd, up, right)
time.sleep(RENDER_MS / 1000.0 * 3)
good = float(np.median(cam.render(eye, fwd, up, right).depth))
print(f"  last good frame reads {good:.4f} m")

with client.lock:
    client.fail_next = True
time.sleep(RENDER_MS / 1000.0 * 3)
t0 = time.perf_counter()
frame = cam.render(eye, fwd, up, right)
after_ms = (time.perf_counter() - t0) * 1000.0
check("render still returns promptly after a failed frame",
      after_ms < CONTROL_BUDGET_MS, f"{after_ms:.4f} ms")
check("the last good frame is kept, not junk",
      abs(float(np.median(frame.depth)) - 5.0) < 0.02,
      f"median depth {float(np.median(frame.depth)):.4f} m")
check("and its depth is still well formed",
      np.isfinite(frame.depth).all()
      and frame.depth.shape == (C.CAM_HEIGHT, C.CAM_WIDTH),
      f"depth {frame.depth.shape}")

print("\n=== shutdown ===")
t0 = time.perf_counter()
cam.close()
close_ms = (time.perf_counter() - t0) * 1000.0
print(f"  close() took {close_ms:.1f} ms")
check("the render thread stops", not cam._thread or not cam._thread.is_alive()
      if cam._thread else True)
check("close() doesn't hang", close_ms < 2500.0)

print()
if fails:
    raise SystemExit(f"ASYNC CAMERA TESTS FAILED: {fails}")
print("ALL ASYNC CAMERA TESTS PASSED")
