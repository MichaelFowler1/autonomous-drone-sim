"""Frontier detection and next-goal selection."""
from collections import deque
import numpy as np

import config as C
from mapping import UNKNOWN, FREE, OCCUPIED


def find_frontier_cells(cls):
    """FREE cells that touch UNKNOWN space (4-connectivity)."""
    free = (cls == FREE)
    unk = (cls == UNKNOWN)
    touch = np.zeros_like(unk)
    touch[:-1, :] |= unk[1:, :]
    touch[1:, :] |= unk[:-1, :]
    touch[:, :-1] |= unk[:, 1:]
    touch[:, 1:] |= unk[:, :-1]
    return free & touch


def cluster(mask, min_size=C.FRONTIER_MIN_CLUSTER):
    """8-connected components of a boolean mask -> list of (centroid, size, cells)."""
    n0, n1 = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    out = []
    idxs = np.argwhere(mask)
    for start in map(tuple, idxs):
        if seen[start]:
            continue
        q = deque([start])
        seen[start] = True
        cells = []
        while q:
            i, j = q.popleft()
            cells.append((i, j))
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if di == 0 and dj == 0:
                        continue
                    a, b = i + di, j + dj
                    if 0 <= a < n0 and 0 <= b < n1 and mask[a, b] and not seen[a, b]:
                        seen[a, b] = True
                        q.append((a, b))
        if len(cells) >= min_size:
            arr = np.array(cells)
            out.append(dict(centroid=arr.mean(axis=0), size=len(cells), cells=arr))
    return out


def rank_frontiers(clusters, robot_cell, res):
    """Utility = size bonus - travel distance. Higher is better."""
    scored = []
    for c in clusters:
        d_cells = np.linalg.norm(c["centroid"] - np.asarray(robot_cell))
        d_m = d_cells * res
        util = C.FRONTIER_SIZE_WEIGHT * (c["size"] * res) - d_m
        scored.append((util, d_m, c))
    scored.sort(key=lambda t: -t[0])
    return scored


def pick_goal_cell(cluster_dict, blocked):
    """Choose a representative cell for a cluster that isn't inside inflation."""
    cells = cluster_dict["cells"]
    cen = cluster_dict["centroid"]
    order = np.argsort(np.linalg.norm(cells - cen, axis=1))
    for k in order:
        i, j = cells[k]
        if not blocked[i, j]:
            return (int(i), int(j))
    return None
