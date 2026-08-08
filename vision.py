"""Turn something seen in the camera into a world-frame goal.

The split that makes this safe: a vision model only ever chooses *where* to
go. It never touches the planner, the safety guards or the controller. So a
model that misidentifies a building picks a bad goal and the drone flies to
the wrong place -- it cannot fly into anything, because everything downstream
of the goal is the same verified code that already does the flying.

Two steps, deliberately separated so the first can be tested without a model:

  pixel_to_world()   pure geometry: a pixel plus its depth -> a world point
  target_to_goal()   that point -> a goal the planner will accept

The ray construction matches mapping.py exactly (pixel centres, same NDC
convention). That matters: the goal has to land in the same coordinate frame
as the occupancy grid the planner searches, or A* will route to a spot that
doesn't correspond to what the camera saw.
"""
import numpy as np

import config as C


def _tans():
    tan_v = np.tan(np.deg2rad(C.CAM_FOV) / 2.0)
    return tan_v * (C.CAM_WIDTH / C.CAM_HEIGHT), tan_v


def pixel_ray(px, py, fwd, up, right):
    """Unit-forward ray through pixel (px, py). Same convention as mapping.py.

    The returned direction has a forward component of exactly 1, so scaling it
    by a planar depth gives the world offset directly.
    """
    tan_h, tan_v = _tans()
    ndc_x = (2.0 * (px + 0.5) / C.CAM_WIDTH - 1.0) * tan_h
    ndc_y = (1.0 - 2.0 * (py + 0.5) / C.CAM_HEIGHT) * tan_v
    return (np.asarray(fwd, dtype=np.float64)
            + ndc_x * np.asarray(right, dtype=np.float64)
            + ndc_y * np.asarray(up, dtype=np.float64))


def pixel_to_world(px, py, depth, eye, fwd, up, right):
    """Pixel + planar depth at that pixel -> world point."""
    return np.asarray(eye, dtype=np.float64) + float(depth) * pixel_ray(
        px, py, fwd, up, right)


def sample_depth(depth_img, px, py, patch=5):
    """Depth at a pixel, tolerant of the model pointing approximately.

    A 7B grounding model lands big targets well and small ones a little off --
    asked for a tree it tends to point just beside the canopy, where the
    camera sees background. So: try a tight patch first and take the median
    (robust to a single bad pixel), and if that patch is mostly sky, widen the
    search and take a near percentile instead, which snaps to whatever solid
    thing is actually next to the point rather than to the skyline behind it.

    Returns None only when there is nothing solid anywhere nearby -- a target
    the depth camera never hit is not a target, and refusing beats aiming at
    the horizon.
    """
    h, w = depth_img.shape
    px = int(np.clip(px, 0, w - 1))
    py = int(np.clip(py, 0, h - 1))
    solid = C.CAM_FAR * 0.98

    r = max(0, patch // 2)
    sub = depth_img[max(0, py - r):py + r + 1, max(0, px - r):px + r + 1]
    hit = sub[sub < solid]
    if hit.size >= max(1, sub.size // 4):
        return float(np.median(hit))

    for r in (patch, patch * 2, patch * 4):
        sub = depth_img[max(0, py - r):py + r + 1, max(0, px - r):px + r + 1]
        hit = sub[sub < solid]
        if hit.size >= max(3, sub.size // 12):
            return float(np.percentile(hit, 25))
    return None


def target_to_goal(px, py, depth_img, eye, fwd, up, right,
                   standoff=None, altitude=None):
    """Locate a pixel in the world and back off to a goal the drone can hold.

    `standoff` is how far short of the surface to stop -- flying *to* a wall
    is not what "go to that building" means. Altitude is taken from the
    drone's current height rather than the target point, so pointing at a
    rooftop or a kerb doesn't command a climb or a descent.

    Returns (goal_xyz, info) or (None, reason).
    """
    standoff = C.VISUAL_STANDOFF if standoff is None else standoff
    d = sample_depth(depth_img, px, py)
    if d is None:
        return None, "nothing solid at that point (out of depth range)"
    if d < C.VISUAL_MIN_RANGE:
        return None, f"target only {d:.1f} m away, already there"

    hit = pixel_to_world(px, py, d, eye, fwd, up, right)

    # Back off along the horizontal component of the view ray. Doing this in
    # the xy plane keeps the standoff meaningful regardless of camera pitch.
    v = hit[:2] - np.asarray(eye[:2], dtype=np.float64)
    dist = float(np.linalg.norm(v))
    if dist < 1e-6:
        return None, "target is directly below the drone"
    keep = max(0.5, dist - standoff)
    goal_xy = np.asarray(eye[:2], dtype=np.float64) + v / dist * keep

    lim = C.WORLD_HALF_EXTENT - 2.0
    goal_xy = np.clip(goal_xy, -lim, lim)

    z = float(eye[2] if altitude is None else altitude)
    z = float(np.clip(z, C.VISUAL_MIN_ALTITUDE, C.VISUAL_MAX_ALTITUDE))

    goal = np.array([goal_xy[0], goal_xy[1], z])
    info = dict(hit=hit, range_m=d, standoff=standoff,
                travel=float(np.linalg.norm(goal[:2] - eye[:2])))
    return goal, info


def seek(llm, description, rgb, depth, eye, fwd, up, right):
    """Ground a phrase in the current frame and turn it into a goal.

    Returns (goal_xyz, note) or (None, reason). The caller feeds the goal to
    the ordinary goto path, so from the autopilot's point of view this is an
    ordinary waypoint -- which is exactly the property that keeps the planner
    and safety layer in charge of everything except the choice of destination.
    """
    found, why = llm.locate(rgb, description)
    if found is None:
        return None, why
    px, py, label = found

    goal, info = target_to_goal(px, py, depth, eye, fwd, up, right)
    if goal is None:
        return None, f"saw {label!r} but {info}"
    return goal, (f"{label!r} at {info['range_m']:.1f} m; "
                  f"flying {info['travel']:.1f} m to within "
                  f"{info['standoff']:.0f} m of it")


def normalized_to_pixel(nx, ny):
    """Model coordinates in 0..1 -> pixel indices.

    Vision models report positions in normalized image space; a couple also
    use 0..1000. Both are accepted so a model switching convention doesn't
    silently aim at the top-left corner.
    """
    nx, ny = float(nx), float(ny)
    if nx > 1.5 or ny > 1.5:            # 0..1000 style
        nx, ny = nx / 1000.0, ny / 1000.0
    nx = float(np.clip(nx, 0.0, 1.0))
    ny = float(np.clip(ny, 0.0, 1.0))
    return nx * (C.CAM_WIDTH - 1), ny * (C.CAM_HEIGHT - 1)


def box_centre(box):
    """[x0,y0,x1,y1] in normalized coords -> pixel centre."""
    x0, y0, x1, y1 = [float(v) for v in box]
    return normalized_to_pixel((x0 + x1) / 2.0, (y0 + y1) / 2.0)
