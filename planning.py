"""A* grid planning with line-of-sight path shortcutting."""
import heapq
import numpy as np

import config as C

_NEIGHBORS = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
              (-1, -1, 1.4142), (-1, 1, 1.4142),
              (1, -1, 1.4142), (1, 1, 1.4142)]


def astar(blocked, unknown, start, goal, unknown_cost=1.6, max_expand=120000):
    """Shortest path over a boolean `blocked` grid.

    Unknown cells are traversable but cost more, so the planner prefers
    confirmed-free routes while still being willing to push into new space.
    Returns a list of (i, j) cells, or None.
    """
    n0, n1 = blocked.shape
    start = (int(start[0]), int(start[1]))
    goal = (int(goal[0]), int(goal[1]))

    def ok(i, j):
        return 0 <= i < n0 and 0 <= j < n1 and not blocked[i, j]

    if not ok(*goal):
        goal = _nearest_free(blocked, goal, radius=8)
        if goal is None:
            return None
    if not ok(*start):
        s = _nearest_free(blocked, start, radius=10)
        if s is None:
            return None
        start = s

    def h(a):
        di, dj = abs(a[0] - goal[0]), abs(a[1] - goal[1])
        return (di + dj) + (1.4142 - 2) * min(di, dj)

    open_heap = [(h(start), 0.0, start)]
    came = {}
    gscore = {start: 0.0}
    closed = set()
    expanded = 0

    while open_heap:
        _, g, cur = heapq.heappop(open_heap)
        if cur in closed:
            continue
        closed.add(cur)
        expanded += 1
        if cur == goal:
            path = [cur]
            while cur in came:
                cur = came[cur]
                path.append(cur)
            return path[::-1]
        if expanded > max_expand:
            return None
        ci, cj = cur
        for di, dj, w in _NEIGHBORS:
            ni, nj = ci + di, cj + dj
            if not ok(ni, nj):
                continue
            step = w * (unknown_cost if unknown[ni, nj] else 1.0)
            ng = g + step
            nxt = (ni, nj)
            if ng < gscore.get(nxt, np.inf):
                gscore[nxt] = ng
                came[nxt] = cur
                heapq.heappush(open_heap, (ng + h(nxt), ng, nxt))
    return None


def _nearest_free(blocked, cell, radius=8):
    n0, n1 = blocked.shape
    ci, cj = cell
    for r in range(radius + 1):
        for di in range(-r, r + 1):
            for dj in range(-r, r + 1):
                if max(abs(di), abs(dj)) != r:
                    continue
                i, j = ci + di, cj + dj
                if 0 <= i < n0 and 0 <= j < n1 and not blocked[i, j]:
                    return (i, j)
    return None


def line_of_sight(blocked, a, b):
    """Supercover line check between two cells."""
    i0, j0 = a
    i1, j1 = b
    di, dj = abs(i1 - i0), abs(j1 - j0)
    n = max(di, dj)
    if n == 0:
        return True
    for k in range(n + 1):
        t = k / n
        i = int(round(i0 + (i1 - i0) * t))
        j = int(round(j0 + (j1 - j0) * t))
        if blocked[i, j]:
            return False
    return True


def shortcut(path, blocked):
    """Greedy string-pulling: keep only the cells we must turn at."""
    if not path or len(path) < 3:
        return list(path or [])
    out = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not line_of_sight(blocked, path[i], path[j]):
            j -= 1
        out.append(path[j])
        i = j
    return out


def path_to_world(grid, cells, altitude):
    pts = grid.cell_to_world(np.array(cells, dtype=np.float64))
    z = np.full((len(pts), 1), altitude)
    return np.hstack([pts, z])


class WaypointFollower:
    """Feeds the position controller a moving carrot along the path."""

    def __init__(self):
        self.path = None      # (K,3) world points
        self.idx = 0

    def set_path(self, path_world):
        self.path = np.asarray(path_world, dtype=np.float64) if path_world is not None else None
        self.idx = 0

    @property
    def active(self):
        return self.path is not None and self.idx < len(self.path)

    def target(self, pos):
        """Advance past reached waypoints, return the current setpoint."""
        if not self.active:
            return None
        while self.idx < len(self.path) - 1:
            d = np.linalg.norm(self.path[self.idx][:2] - pos[:2])
            if d < C.WAYPOINT_LOOKAHEAD:
                self.idx += 1
            else:
                break
        return self.path[self.idx]

    def finished(self, pos, tol=C.GOAL_REACHED_RADIUS):
        if self.path is None:
            return True
        return (self.idx >= len(self.path) - 1 and
                np.linalg.norm(self.path[-1][:2] - pos[:2]) < tol)

    def remaining_distance(self, pos):
        if not self.active:
            return 0.0
        pts = self.path[self.idx:]
        d = np.linalg.norm(pts[0][:2] - pos[:2])
        if len(pts) > 1:
            d += float(np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1).sum())
        return d
