"""2D log-odds occupancy grid built from the onboard depth camera.

The depth image is converted into a 'virtual laser scan' by keeping only
near-horizontal rays, then each ray is traced through the grid: cells along
the ray become free, the endpoint becomes occupied.
"""
import numpy as np

import config as C

UNKNOWN, FREE, OCCUPIED = 0, 1, 2


class OccupancyGrid:
    def __init__(self):
        self.res = C.MAP_RES
        self.n = int(round(C.MAP_SIZE / C.MAP_RES))
        self.origin = -C.MAP_SIZE / 2.0          # world coord of cell 0
        self.log = np.zeros((self.n, self.n), dtype=np.float32)
        self._precompute_rays()

    # ------------------------------------------------------------ conversions
    def world_to_cell(self, xy):
        xy = np.atleast_2d(xy)
        idx = np.floor((xy - self.origin) / self.res).astype(np.int32)
        return idx

    def cell_to_world(self, ij):
        ij = np.atleast_2d(np.asarray(ij, dtype=np.float64))
        return self.origin + (ij + 0.5) * self.res

    def in_bounds(self, idx):
        return ((idx[:, 0] >= 0) & (idx[:, 0] < self.n) &
                (idx[:, 1] >= 0) & (idx[:, 1] < self.n))

    # ------------------------------------------------------------ ray caching
    def _precompute_rays(self):
        """Per-pixel normalized image-plane offsets, computed once."""
        tan_v = np.tan(np.deg2rad(C.CAM_FOV) / 2.0)
        tan_h = tan_v * (C.CAM_WIDTH / C.CAM_HEIGHT)
        # sample a horizontal band of rows -- cheap and enough for 2D mapping
        r0 = int(C.CAM_HEIGHT * 0.25)
        r1 = int(C.CAM_HEIGHT * 0.75)
        rows = np.arange(r0, r1, 2)
        cols = np.arange(0, C.CAM_WIDTH)
        self.rows, self.cols = rows, cols
        ndc_x = (2.0 * (cols + 0.5) / C.CAM_WIDTH - 1.0) * tan_h    # (W,)
        ndc_y = (1.0 - 2.0 * (rows + 0.5) / C.CAM_HEIGHT) * tan_v   # (Rb,)
        self.cx_unit = ndc_x[None, :]      # (1, W)
        self.cy_unit = ndc_y[:, None]      # (Rb, 1)

    # ------------------------------------------------------------ integration
    def scan_from_depth(self, depth, eye, fwd, up, right):
        """Depth image -> (azimuths, ranges, hit_flags) horizontal scan."""
        band = depth[self.rows, :]                     # (Rb, W)
        cx = band * self.cx_unit                       # camera-right offset
        cy = band * self.cy_unit                       # camera-up offset
        cz = band                                      # forward

        # world-frame offset from the camera eye
        dx = cx * right[0] + cy * up[0] + cz * fwd[0]
        dy = cx * right[1] + cy * up[1] + cz * fwd[1]
        dz = cx * right[2] + cy * up[2] + cz * fwd[2]

        horiz = np.hypot(dx, dy)
        with np.errstate(divide="ignore", invalid="ignore"):
            elev = np.arctan2(dz, np.maximum(horiz, 1e-6))
        # Reject ground returns: keep only near-horizontal rays whose hit point
        # is well above the floor. Without this, low flight paints a ring of
        # phantom walls around the drone.
        world_z = eye[2] + dz
        valid = ((np.abs(elev) < C.MAX_RAY_ELEVATION) & (horiz > 0.3) &
                 (world_z > C.MIN_OBSTACLE_HEIGHT))
        if not valid.any():
            return None

        az = np.arctan2(dy, dx)
        rng = horiz
        hit = band < (C.CAM_MAX_RANGE)

        az = az[valid]
        rng = rng[valid]
        hit = hit[valid]

        # bin by azimuth, keep nearest return per bin
        nb = 180
        bi = np.clip(((az + np.pi) / (2 * np.pi) * nb).astype(np.int32), 0, nb - 1)
        best = np.full(nb, np.inf, dtype=np.float32)
        np.minimum.at(best, bi, rng)
        keep = np.isfinite(best)
        if not keep.any():
            return None

        # recover whether the winning return was a real hit or a max-range miss
        bin_az = (np.arange(nb) + 0.5) / nb * 2 * np.pi - np.pi
        # a bin is a "hit" if its nearest range is inside trusted range
        bin_hit = best < C.CAM_MAX_RANGE
        return bin_az[keep], np.minimum(best[keep], C.CAM_MAX_RANGE), bin_hit[keep]

    def integrate_scan(self, eye_xy, az, rng, hit):
        """Trace rays: free along the beam, occupied at the endpoint."""
        res = self.res
        max_steps = int(np.ceil(C.CAM_MAX_RANGE / res)) + 1
        t = (np.arange(max_steps, dtype=np.float32) + 0.5) * res    # (S,)

        dirs = np.stack([np.cos(az), np.sin(az)], axis=1)           # (N,2)
        pts = eye_xy[None, None, :] + dirs[:, None, :] * t[None, :, None]
        free_mask = t[None, :] < (rng[:, None] - res * 0.7)         # (N,S)

        flat = pts.reshape(-1, 2)[free_mask.reshape(-1)]
        if flat.size:
            idx = self.world_to_cell(flat)
            ok = self.in_bounds(idx)
            idx = idx[ok]
            if idx.size:
                lin = np.unique(idx[:, 0] * self.n + idx[:, 1])
                fi, fj = lin // self.n, lin % self.n
                self.log[fi, fj] -= C.LOGODDS_MISS

        if hit.any():
            ends = eye_xy[None, :] + dirs[hit] * rng[hit][:, None]
            idx = self.world_to_cell(ends)
            ok = self.in_bounds(idx)
            idx = idx[ok]
            if idx.size:
                lin = np.unique(idx[:, 0] * self.n + idx[:, 1])
                hi, hj = lin // self.n, lin % self.n
                self.log[hi, hj] += C.LOGODDS_HIT + C.LOGODDS_MISS

        np.clip(self.log, C.LOGODDS_MIN, C.LOGODDS_MAX, out=self.log)

    def update(self, depth, eye, fwd, up, right):
        scan = self.scan_from_depth(depth, eye, fwd, up, right)
        if scan is None:
            return False
        az, rng, hit = scan
        self.integrate_scan(np.asarray(eye[:2], dtype=np.float32), az, rng, hit)
        return True

    # ------------------------------------------------------------- accessors
    def classified(self):
        out = np.zeros_like(self.log, dtype=np.uint8)
        out[self.log > C.OCC_THRESH] = OCCUPIED
        out[self.log < C.FREE_THRESH] = FREE
        return out

    def inflated_obstacles(self, radius=None):
        """Boolean grid of cells a drone of `radius` may not occupy."""
        radius = C.BODY_RADIUS if radius is None else radius
        occ = self.log > C.OCC_THRESH
        r = int(np.ceil(radius / self.res))
        if r <= 0:
            return occ
        out = occ.copy()
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                if dx * dx + dy * dy > r * r:
                    continue
                out |= np.roll(np.roll(occ, dx, axis=0), dy, axis=1)
        return out

    def explored_fraction(self):
        cls = self.classified()
        return float((cls != UNKNOWN).mean())

    def stats(self):
        cls = self.classified()
        total = cls.size
        return dict(
            free=int((cls == FREE).sum()),
            occupied=int((cls == OCCUPIED).sum()),
            unknown=int((cls == UNKNOWN).sum()),
            explored_pct=100.0 * (cls != UNKNOWN).sum() / total,
        )
