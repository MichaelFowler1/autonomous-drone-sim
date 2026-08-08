"""Does a pixel project to the world point that is actually in that pixel?

This is the load-bearing half of visual seeking. The vision model's job is
only to say *which pixel*; everything about where that lands in the world is
this geometry, and it is testable without a model, a GPU or a network.

The strong check is a round trip against the renderer itself: put an object
at a known place, render, find the pixel it occupies, project that pixel back
out through the depth buffer, and land on the object again. If the ray
convention, the FOV, or the camera basis were wrong, the point comes back
somewhere else.
"""
import numpy as np
import pybullet as p

import config as C
import vision as V
from fake_colosseum import camera_from_yaw_pitch

fails = []


def check(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"   {detail}" if detail else ""))
    if not cond:
        fails.append(name)


print("=== ray convention matches mapping.py ===")
# mapping.py builds its rays from the same NDC formula; if these drift apart
# the goal lands in a different frame than the occupancy grid the planner
# searches, and A* routes somewhere the camera never looked.
tan_v = np.tan(np.deg2rad(C.CAM_FOV) / 2.0)
tan_h = tan_v * (C.CAM_WIDTH / C.CAM_HEIGHT)
fwd, up, right = camera_from_yaw_pitch(0.0, 0.0)

centre = V.pixel_ray((C.CAM_WIDTH - 1) / 2.0, (C.CAM_HEIGHT - 1) / 2.0,
                     fwd, up, right)
check("centre pixel looks straight ahead",
      np.allclose(centre, fwd, atol=1e-9),
      f"{np.round(centre, 6)}")

r_edge = V.pixel_ray(C.CAM_WIDTH - 1, (C.CAM_HEIGHT - 1) / 2.0, fwd, up, right)
ang = np.rad2deg(np.arctan2(np.dot(r_edge, right), np.dot(r_edge, fwd)))
check("right edge sits at half the horizontal FOV",
      abs(ang - np.rad2deg(np.arctan(tan_h))) < 0.5,
      f"{ang:.2f} deg vs {np.rad2deg(np.arctan(tan_h)):.2f} expected")

t_edge = V.pixel_ray((C.CAM_WIDTH - 1) / 2.0, 0, fwd, up, right)
ang = np.rad2deg(np.arctan2(np.dot(t_edge, up), np.dot(t_edge, fwd)))
check("top edge sits at half the vertical FOV",
      abs(ang - np.rad2deg(np.arctan(tan_v))) < 0.5,
      f"{ang:.2f} deg vs {np.rad2deg(np.arctan(tan_v)):.2f} expected")

check("forward component is exactly 1 (so depth scales directly)",
      abs(float(np.dot(V.pixel_ray(11, 91, fwd, up, right), fwd)) - 1.0) < 1e-12)

print("\n=== normalized coordinates ===")
px, py = V.normalized_to_pixel(0.5, 0.5)
check("0.5,0.5 is the image centre",
      abs(px - (C.CAM_WIDTH - 1) / 2) < 1e-9 and abs(py - (C.CAM_HEIGHT - 1) / 2) < 1e-9,
      f"({px:.1f}, {py:.1f})")
px2, py2 = V.normalized_to_pixel(500, 500)
check("0..1000 convention is detected and rescaled",
      abs(px2 - px) < 1e-9 and abs(py2 - py) < 1e-9,
      "a model reporting 0..1000 must not aim at the corner")
px3, py3 = V.normalized_to_pixel(-4.0, 9.9)
check("out-of-range values are clamped, not wrapped",
      0 <= px3 <= C.CAM_WIDTH and 0 <= py3 <= C.CAM_HEIGHT)
bx, by = V.box_centre([0.25, 0.25, 0.75, 0.75])
check("box centre is its middle", abs(bx - px) < 1e-9 and abs(by - py) < 1e-9)

# ------------------------------------------------- round trip via the renderer
print("\n=== round trip: place an object, find its pixel, project it back ===")
cid = p.connect(p.DIRECT)
p.setGravity(0, 0, -C.GRAVITY, physicsClientId=cid)

# A tall thin red post at a known spot, against a far wall so the background
# depth is unambiguous.
POST = np.array([6.0, 2.0])
col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.25, 0.25, 3.0],
                             physicsClientId=cid)
vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.25, 0.25, 3.0],
                          rgbaColor=[1, 0, 0, 1], physicsClientId=cid)
p.createMultiBody(0, col, vis, basePosition=[POST[0], POST[1], 3.0],
                  physicsClientId=cid)
wcol = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.2, 30, 15],
                              physicsClientId=cid)
wvis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.2, 30, 15],
                           rgbaColor=[0.6, 0.6, 0.6, 1], physicsClientId=cid)
p.createMultiBody(0, wcol, wvis, basePosition=[16.0, 0, 15],
                  physicsClientId=cid)

import camera_backends as CB   # noqa: E402
cam = CB.PyBulletCamera(cid)

worst = 0.0
for eye, yaw, pitch in [(np.array([0.0, 0.0, 2.0]), 0.0, 0.0),
                        (np.array([-2.0, -3.0, 2.5]), 12.0, -8.0),
                        (np.array([1.0, 5.0, 3.0]), -25.0, -5.0),
                        (np.array([-4.0, 1.5, 1.5]), 6.0, 4.0)]:
    f, u, r = camera_from_yaw_pitch(yaw, pitch)
    frame = cam.render(eye, f, u, r)
    # find the reddest pixel -- that's the post
    rgb = frame.rgb.astype(np.int16)
    redness = rgb[:, :, 0] - (rgb[:, :, 1] + rgb[:, :, 2]) // 2
    if redness.max() < 40:
        check(f"post visible from {eye} yaw {yaw}", False, "not in frame")
        continue
    ys, xs = np.nonzero(redness > redness.max() * 0.6)
    px, py = float(xs.mean()), float(ys.mean())

    d = V.sample_depth(frame.depth, px, py)
    pt = V.pixel_to_world(px, py, d, eye, f, u, r)
    err = float(np.linalg.norm(pt[:2] - POST))
    worst = max(worst, err)
    print(f"  eye={np.round(eye,1)} yaw={yaw:+5.0f}  pixel=({px:5.1f},{py:5.1f}) "
          f"depth={d:5.2f} m -> ({pt[0]:+6.2f},{pt[1]:+6.2f})  err {err*100:5.1f} cm")

# The post is 0.5 m across, so the reddest-pixel centroid sits on its near
# face rather than its axis. Half a metre covers that plus depth-buffer slop.
check("projected point lands on the post from every viewpoint", worst < 0.5,
      f"worst error {worst * 100:.1f} cm across 4 viewpoints")

print("\n=== goal construction ===")
eye = np.array([0.0, 0.0, 2.0])
f, u, r = camera_from_yaw_pitch(0.0, 0.0)
frame = cam.render(eye, f, u, r)
rgb = frame.rgb.astype(np.int16)
redness = rgb[:, :, 0] - (rgb[:, :, 1] + rgb[:, :, 2]) // 2
ys, xs = np.nonzero(redness > redness.max() * 0.6)
px, py = float(xs.mean()), float(ys.mean())

goal, info = V.target_to_goal(px, py, frame.depth, eye, f, u, r)
check("a goal is produced", goal is not None, str(info))
if goal is not None:
    gap = float(np.linalg.norm(goal[:2] - POST))
    print(f"  target at {info['range_m']:.2f} m -> goal "
          f"({goal[0]:+.2f},{goal[1]:+.2f},{goal[2]:.2f}), "
          f"{gap:.2f} m short of the post")
    check("goal stops short of the target, not on it",
          abs(gap - C.VISUAL_STANDOFF) < 0.6,
          f"{gap:.2f} m vs {C.VISUAL_STANDOFF:.1f} m standoff")
    check("goal holds the drone's altitude, not the target's",
          abs(goal[2] - eye[2]) < 1e-9,
          "aiming at a rooftop must not command a climb")
    check("goal is inside the world bounds",
          bool(np.all(np.abs(goal[:2]) < C.WORLD_HALF_EXTENT)))

print("\n=== refusals ===")
sky, _ = V.target_to_goal(px, 2, frame.depth, eye, f, u, r)
# aim at the top row: above the wall, nothing solid
g_none, why = V.target_to_goal(80, 0, np.full_like(frame.depth, C.CAM_FAR),
                               eye, f, u, r)
check("all-sky depth is refused rather than aimed at", g_none is None, why)
near = np.full_like(frame.depth, 0.6)
g_near, why2 = V.target_to_goal(80, 60, near, eye, f, u, r)
check("a target already within reach is refused", g_near is None, why2)

p.disconnect(cid)
print("\n=== model reply parsing ===")
# A grounding model asked to find "a building" in a street full of them
# really does reply with one object per building. A greedy {.*} regex spans
# them all into invalid JSON; a lazy {.*?} breaks the nested "args" object in
# a command. Both failure modes are pinned here.
from commander import _extract_json, _extract_command   # noqa: E402

TWO_OBJECTS = ('{"found": true, "point": [892, 376]}\n'
               '{"found": true, "point": [545, 120]}')
FENCED = '```json\n{"action": "explore", "args": {}}\n```'
PROSE = 'Sure! Here you go:\n{"action": "land"}'

check("two objects back to back: takes the first",
      (_extract_json(TWO_OBJECTS) or {}).get("point") == [892, 376],
      "this is the reply that broke seeking in testing")
check("nested object survives",
      (_extract_json('{"action": "goto", "args": {"x": 1, "y": 2}}') or {}).get("args") == {"x": 1, "y": 2})
check("code fences stripped",
      (_extract_json(FENCED) or {}).get("action") == "explore")
check("prose before the json is ignored",
      (_extract_json(PROSE) or {}).get("action") == "land")
check("a brace inside a string does not end the object",
      (_extract_json('{"label": "the } building", "found": true}') or {}).get("found") is True)
check("an escaped quote does not end the string",
      (_extract_json('{"label": "say \\"hi\\" now", "found": true}') or {}).get("found") is True)
check("no json at all returns nothing",
      _extract_json("I cannot help with that.") is None)
cmd = _extract_command('{"action": "goto", "args": {"x": 3, "y": 4}}', "x")
check("a nested command still parses", cmd is not None and cmd.args == {"x": 3, "y": 4})


print()
if fails:
    raise SystemExit(f"VISION GEOMETRY FAILED: {fails}")
print("ALL VISION GEOMETRY TESTS PASSED")
