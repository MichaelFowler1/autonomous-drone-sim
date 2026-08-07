"""Live occupancy-map and camera visualisation (OpenCV windows)."""
import numpy as np

import config as C
import exploration as EX
from mapping import UNKNOWN, FREE, OCCUPIED

try:
    import cv2
except ImportError:
    cv2 = None

COL_UNKNOWN = (58, 55, 52)
COL_FREE = (205, 200, 192)
COL_OCC = (48, 48, 170)
COL_FRONTIER = (196, 190, 60)
COL_PATH = (90, 210, 110)
COL_GOAL = (200, 90, 220)
COL_DRONE = (60, 70, 235)


def _to_img(grid, autopilot, show_frontiers=True):
    cls = grid.classified()
    n = grid.n
    img = np.zeros((n, n, 3), dtype=np.uint8)
    img[cls == UNKNOWN] = COL_UNKNOWN
    img[cls == FREE] = COL_FREE
    img[cls == OCCUPIED] = COL_OCC

    if show_frontiers:
        f = EX.find_frontier_cells(cls)
        img[f] = COL_FRONTIER

    # array is [ix, iy]; display with x right, y up
    img = np.flipud(np.transpose(img, (1, 0, 2)))
    return np.ascontiguousarray(img)


def _cell_to_px(grid, ij, scale):
    """(ix, iy) -> pixel (col, row) in the scaled, flipped image."""
    col = int(ij[0] * scale + scale / 2)
    row = int((grid.n - 1 - ij[1]) * scale + scale / 2)
    return col, row


def map_view(grid, autopilot, scale=3):
    img = _to_img(grid, autopilot)
    img = cv2.resize(img, (grid.n * scale, grid.n * scale),
                     interpolation=cv2.INTER_NEAREST)

    # planned path
    path = autopilot.follower.path
    if path is not None and len(path) > 1:
        cells = grid.world_to_cell(path[:, :2])
        pts = [ _cell_to_px(grid, c, scale) for c in cells ]
        for a, b in zip(pts[:-1], pts[1:]):
            cv2.line(img, a, b, COL_PATH, 2, cv2.LINE_AA)

    # goal
    if autopilot.goal_world is not None:
        g = grid.world_to_cell(autopilot.goal_world[:2])[0]
        cv2.drawMarker(img, _cell_to_px(grid, g, scale), COL_GOAL,
                       cv2.MARKER_STAR, 14, 2)

    # drone + heading
    st = autopilot.drone.state()
    dc = grid.world_to_cell(st["pos"][:2])[0]
    px = _cell_to_px(grid, dc, scale)
    cv2.circle(img, px, 6, COL_DRONE, -1, cv2.LINE_AA)
    hx = int(px[0] + 16 * np.cos(st["yaw"]))
    hy = int(px[1] - 16 * np.sin(st["yaw"]))
    cv2.line(img, px, (hx, hy), COL_DRONE, 2, cv2.LINE_AA)

    # hud
    s = grid.stats()
    p = st["pos"]
    lines = [
        f"{autopilot.state}   {s['explored_pct']:5.1f}% mapped",
        f"pos ({p[0]:+.1f}, {p[1]:+.1f}, {p[2]:.1f})  yaw {np.rad2deg(st['yaw']):+.0f}",
    ]
    for k, txt in enumerate(lines):
        cv2.putText(img, txt, (8, 20 + 20 * k), cv2.FONT_HERSHEY_SIMPLEX,
                    0.52, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, txt, (8, 20 + 20 * k), cv2.FONT_HERSHEY_SIMPLEX,
                    0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def camera_view(rgb, depth, scale=3):
    cam = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cam = cv2.resize(cam, (rgb.shape[1] * scale, rgb.shape[0] * scale),
                     interpolation=cv2.INTER_NEAREST)
    d = np.clip(depth / C.CAM_MAX_RANGE, 0, 1)
    dimg = cv2.applyColorMap((255 * (1 - d)).astype(np.uint8), cv2.COLORMAP_TURBO)
    dimg = cv2.resize(dimg, (depth.shape[1] * scale, depth.shape[0] * scale),
                      interpolation=cv2.INTER_NEAREST)
    cv2.putText(cam, "RGB", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(dimg, "DEPTH", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([cam, dimg])


def show(grid, autopilot, rgb, depth):
    if cv2 is None:
        return
    cv2.imshow("occupancy map", map_view(grid, autopilot))
    if rgb is not None:
        cv2.imshow("onboard camera", camera_view(rgb, depth))
    cv2.waitKey(1)


def close():
    if cv2 is not None:
        cv2.destroyAllWindows()
