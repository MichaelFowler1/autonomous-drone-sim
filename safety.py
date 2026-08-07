"""Reactive safety layer.

Sits between the mission state machine and the flight controller. Two
independent guards, because the map can be stale but the camera never is:

  1. Map guard   -- truncate the setpoint before the first inflated-obstacle
                    cell on the way there, and push away from nearby walls.
  2. Camera guard-- if the live depth image shows something close in the
                    forward cone, cancel forward motion immediately.
"""
import numpy as np

import config as C

STOP_RANGE = 1.3        # m, camera guard trigger
SKIP_NEAR = 0.55        # m, ignore obstacles this close when truncating
REPULSE_RADIUS = 1.6    # m, map guard push-off distance
REPULSE_GAIN = 0.9
MAX_REPULSE = 1.2       # m of setpoint displacement


class SafetyFilter:
    def __init__(self, grid):
        self.grid = grid
        self.blocked = None
        self.min_forward_range = np.inf
        self.tripped = False
        self.last_reason = ""

    # ------------------------------------------------------------ camera guard
    def update_from_depth(self, depth, eye=None, fwd=None, up=None, right=None):
        """Nearest *wall-like* obstacle in the forward cone.

        Ground returns are excluded: the camera is pitched down slightly, so
        during takeoff and low flight the floor would otherwise read as an
        imminent collision. We keep only near-horizontal rays whose hit point
        is meaningfully above the ground plane.
        """
        h, w = depth.shape
        r0, r1 = int(h * 0.25), int(h * 0.75)
        c0, c1 = int(w * 0.28), int(w * 0.72)
        sub = depth[r0:r1:3, c0:c1:3]

        if fwd is None:
            self.min_forward_range = float(sub.min())
            return

        rows = np.arange(r0, r1, 3)
        cols = np.arange(c0, c1, 3)
        tan_v = np.tan(np.deg2rad(C.CAM_FOV) / 2.0)
        tan_h = tan_v * (w / h)
        ndc_x = (2.0 * (cols + 0.5) / w - 1.0) * tan_h
        ndc_y = (1.0 - 2.0 * (rows + 0.5) / h) * tan_v

        cx = sub * ndc_x[None, :]
        cy = sub * ndc_y[:, None]
        cz = sub
        dx = cx * right[0] + cy * up[0] + cz * fwd[0]
        dy = cx * right[1] + cy * up[1] + cz * fwd[1]
        dz = cx * right[2] + cy * up[2] + cz * fwd[2]

        horiz = np.hypot(dx, dy)
        elev = np.arctan2(dz, np.maximum(horiz, 1e-6))
        world_z = eye[2] + dz

        keep = (np.abs(elev) < np.deg2rad(25.0)) & (world_z > 0.45) & (sub < C.CAM_FAR * 0.98)
        self.min_forward_range = float(horiz[keep].min()) if keep.any() else np.inf

    # --------------------------------------------------------------- map guard
    def _first_blocked(self, pos_xy, sp_xy):
        g = self.grid
        d = sp_xy - pos_xy
        dist = float(np.linalg.norm(d))
        if dist < 1e-6 or self.blocked is None:
            return None
        n = max(2, int(dist / (g.res * 0.5)))
        ts = np.linspace(0.0, 1.0, n)
        pts = pos_xy[None, :] + d[None, :] * ts[:, None]
        cells = g.world_to_cell(pts)
        ok = g.in_bounds(cells)
        cells = cells[ok]
        ts = ts[ok]
        if cells.size == 0:
            return None
        # Ignore blocked cells we are already standing in -- otherwise a drone
        # that drifts inside an inflated zone gets clamped to zero motion and
        # can never leave. Repulsion handles that case instead.
        near = (ts * dist) < SKIP_NEAR
        hits = self.blocked[cells[:, 0], cells[:, 1]] & ~near
        if not hits.any():
            return None
        k = int(np.argmax(hits))
        return float(ts[k]) * dist

    def _repulsion(self, pos_xy):
        g = self.grid
        if self.blocked is None:
            return np.zeros(2)
        r = int(np.ceil(REPULSE_RADIUS / g.res))
        c = g.world_to_cell(pos_xy)[0]
        i0, i1 = max(0, c[0] - r), min(g.n, c[0] + r + 1)
        j0, j1 = max(0, c[1] - r), min(g.n, c[1] + r + 1)
        sub = self.blocked[i0:i1, j0:j1]
        if not sub.any():
            return np.zeros(2)
        ii, jj = np.nonzero(sub)
        cells = np.stack([ii + i0, jj + j0], axis=1)
        pts = g.cell_to_world(cells.astype(np.float64))
        delta = pos_xy[None, :] - pts
        dist = np.linalg.norm(delta, axis=1)
        m = (dist > 1e-3) & (dist < REPULSE_RADIUS)
        if not m.any():
            return np.zeros(2)
        delta, dist = delta[m], dist[m]
        w = (1.0 / dist - 1.0 / REPULSE_RADIUS)
        push = (delta / dist[:, None] * w[:, None]).sum(axis=0) * REPULSE_GAIN
        n = np.linalg.norm(push)
        if n > MAX_REPULSE:
            push *= MAX_REPULSE / n
        return push

    # -------------------------------------------------------------------- api
    def filter(self, pos, sp, yaw):
        """Return a setpoint that is safe to command right now."""
        self.tripped = False
        self.last_reason = ""
        sp = np.array(sp, dtype=np.float64)
        pos = np.asarray(pos, dtype=np.float64)

        # --- camera guard: something close ahead, kill forward motion
        if self.min_forward_range < STOP_RANGE:
            fwd = np.array([np.cos(yaw), np.sin(yaw)])
            move = sp[:2] - pos[:2]
            if float(np.dot(move, fwd)) > 0.0:
                sp[:2] = pos[:2] - fwd * 0.25   # ease back off the wall
                self.tripped = True
                self.last_reason = f"camera: obstacle at {self.min_forward_range:.2f} m"

        # --- map guard: truncate before the first blocked cell
        hit = self._first_blocked(pos[:2], sp[:2])
        if hit is not None:
            d = sp[:2] - pos[:2]
            dist = float(np.linalg.norm(d))
            safe = max(0.0, hit - C.BODY_RADIUS - 0.15)
            if safe < dist and dist > 1e-6:
                sp[:2] = pos[:2] + d / dist * safe
                self.tripped = True
                if not self.last_reason:
                    self.last_reason = f"map: obstacle {hit:.2f} m along path"

        # --- always push away from nearby walls
        sp[:2] = sp[:2] + self._repulsion(pos[:2])
        return sp
