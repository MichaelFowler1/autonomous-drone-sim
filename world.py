"""Procedural world: ground, boundary walls, and a scatter of buildings."""
import numpy as np
import pybullet as p

import config as C

PALETTE = [
    [0.75, 0.32, 0.28, 1.0],
    [0.30, 0.45, 0.70, 1.0],
    [0.85, 0.70, 0.35, 1.0],
    [0.35, 0.60, 0.45, 1.0],
    [0.55, 0.45, 0.65, 1.0],
    [0.70, 0.55, 0.40, 1.0],
]


def _box(client, half_extents, position, color, mass=0.0):
    col = p.createCollisionShape(
        p.GEOM_BOX, halfExtents=half_extents, physicsClientId=client)
    vis = p.createVisualShape(
        p.GEOM_BOX, halfExtents=half_extents, rgbaColor=color,
        physicsClientId=client)
    return p.createMultiBody(
        baseMass=mass,
        baseCollisionShapeIndex=col,
        baseVisualShapeIndex=vis,
        basePosition=position,
        physicsClientId=client,
    )


def build_world(client, seed=C.WORLD_SEED):
    """Create the environment.

    Returns a list of (x, y, hx, hy) building footprints. This is ground
    truth used only for progress scoring -- the drone never reads it.
    """
    rng = np.random.default_rng(seed)
    E = C.WORLD_HALF_EXTENT

    _box(client, [E, E, 0.05], [0, 0, -0.05], [0.42, 0.45, 0.42, 1.0])

    wall_h = 12.0   # tall enough that the drone cannot climb out
    for sx, sy, hx, hy in [(E, 0, 0.2, E), (-E, 0, 0.2, E),
                           (0, E, E, 0.2), (0, -E, E, 0.2)]:
        _box(client, [hx, hy, wall_h / 2], [sx, sy, wall_h / 2],
             [0.55, 0.55, 0.58, 1.0])

    footprints = []
    placed = []
    attempts = 0
    while len(placed) < C.N_BUILDINGS and attempts < 600:
        attempts += 1
        hx = float(rng.uniform(1.2, 3.5))
        hy = float(rng.uniform(1.2, 3.5))
        h = float(rng.uniform(2.5, 7.0))
        x = float(rng.uniform(-E + 4, E - 4))
        y = float(rng.uniform(-E + 4, E - 4))

        if abs(x) < 5.0 and abs(y) < 5.0:
            continue  # keep the takeoff area clear
        ok = True
        for (px, py, phx, phy) in placed:
            if abs(x - px) < (hx + phx + 3.0) and abs(y - py) < (hy + phy + 3.0):
                ok = False
                break
        if not ok:
            continue

        color = PALETTE[len(placed) % len(PALETTE)]
        _box(client, [hx, hy, h / 2], [x, y, h / 2], color)
        placed.append((x, y, hx, hy))
        footprints.append((x, y, hx, hy))

    for _ in range(6):
        x = float(rng.uniform(-E + 3, E - 3))
        y = float(rng.uniform(-E + 3, E - 3))
        if abs(x) < 4 and abs(y) < 4:
            continue
        _box(client, [0.4, 0.4, 1.5], [x, y, 1.5], [0.9, 0.9, 0.92, 1.0])
        footprints.append((x, y, 0.4, 0.4))

    return footprints
