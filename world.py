"""Procedural world: textured ground, boundary walls, varied buildings, props.

The building *layout* is deliberately unchanged from the original box world:
positions and footprints come off the same RNG stream in the same order, so a
given seed lays out the same city it always did. Everything cosmetic —
archetype, tint, roof style — draws from a second, independent RNG, which
keeps the verified flight and mapping behaviour intact while the world stops
looking like a pile of crates.

Props (trees, lamp posts, parked cars) are real collision geometry, not
decals. They are placed with the same spacing rule as buildings and kept out
of the takeoff area, so they add navigational interest without quietly
breaking the collision-free guarantee.
"""
import numpy as np
import pybullet as p

import config as C
import textures as TEX

# Facade tints, RGBA, matched to the generated facade textures so an
# untextured fallback still looks like the same city.
PALETTE = [
    [0.74, 0.46, 0.42, 1.0],
    [0.46, 0.58, 0.72, 1.0],
    [0.82, 0.72, 0.54, 1.0],
    [0.52, 0.66, 0.56, 1.0],
    [0.66, 0.60, 0.70, 1.0],
    [0.72, 0.64, 0.56, 1.0],
]

ROOF_RGBA = [0.50, 0.49, 0.48, 1.0]
TRUNK_RGBA = [0.32, 0.24, 0.17, 1.0]
LEAF_RGBA = [0.20, 0.40, 0.19, 1.0]
POLE_RGBA = [0.28, 0.29, 0.31, 1.0]
LAMP_RGBA = [0.95, 0.90, 0.70, 1.0]
CAR_RGBA = [
    [0.70, 0.18, 0.18, 1.0],
    [0.16, 0.20, 0.55, 1.0],
    [0.85, 0.85, 0.88, 1.0],
    [0.18, 0.42, 0.28, 1.0],
]


class _Textures:
    """Loads the generated PNGs once per physics client."""

    def __init__(self, client):
        self.client = client
        self.ids = {}
        try:
            paths = TEX.generate()
        except Exception as exc:                # never let art break the sim
            print(f"[world] texture generation skipped ({exc})")
            paths = {}
        for name, path in paths.items():
            try:
                self.ids[name] = p.loadTexture(path, physicsClientId=client)
            except Exception:
                pass

    def apply(self, body, name):
        tid = self.ids.get(name)
        if tid is None:
            return
        try:
            p.changeVisualShape(body, -1, textureUniqueId=tid,
                                physicsClientId=self.client)
        except Exception:
            pass


# ------------------------------------------------------------------ primitives
def _box(client, half_extents, position, color, mass=0.0, orientation=None,
         collide=True):
    col = -1
    if collide:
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
        baseOrientation=[0, 0, 0, 1] if orientation is None else orientation,
        physicsClientId=client,
    )


def _cylinder(client, radius, height, position, color, collide=True,
              orientation=None):
    col = -1
    if collide:
        col = p.createCollisionShape(
            p.GEOM_CYLINDER, radius=radius, height=height,
            physicsClientId=client)
    vis = p.createVisualShape(
        p.GEOM_CYLINDER, radius=radius, length=height, rgbaColor=color,
        physicsClientId=client)
    return p.createMultiBody(
        baseMass=0.0,
        baseCollisionShapeIndex=col,
        baseVisualShapeIndex=vis,
        basePosition=position,
        baseOrientation=[0, 0, 0, 1] if orientation is None else orientation,
        physicsClientId=client,
    )


def _sphere(client, radius, position, color, collide=True):
    col = -1
    if collide:
        col = p.createCollisionShape(
            p.GEOM_SPHERE, radius=radius, physicsClientId=client)
    vis = p.createVisualShape(
        p.GEOM_SPHERE, radius=radius, rgbaColor=color, physicsClientId=client)
    return p.createMultiBody(
        baseMass=0.0,
        baseCollisionShapeIndex=col,
        baseVisualShapeIndex=vis,
        basePosition=position,
        physicsClientId=client,
    )


# ------------------------------------------------------------------ buildings
def _slab_tower(client, tex, x, y, hx, hy, h, tint):
    """A plain slab with a parapet and a rooftop plant box."""
    body = _box(client, [hx, hy, h / 2], [x, y, h / 2], PALETTE[tint])
    tex.apply(body, f"facade_{tint}.png")

    cap = _box(client, [hx * 1.04, hy * 1.04, 0.12], [x, y, h + 0.12], ROOF_RGBA)
    tex.apply(cap, "roof.png")

    ph = min(hx, hy) * 0.45
    plant = _box(client, [ph, ph, 0.45], [x, y, h + 0.65], ROOF_RGBA)
    tex.apply(plant, "roof.png")
    return h + 1.1


def _setback_tower(client, tex, x, y, hx, hy, h, tint):
    """Stacked tiers, each one stepped in. Reads as a real high-rise."""
    tiers = 3
    z = 0.0
    for i in range(tiers):
        f = 1.0 - 0.22 * i
        th = h / tiers
        body = _box(client, [hx * f, hy * f, th / 2], [x, y, z + th / 2],
                    PALETTE[tint])
        tex.apply(body, f"facade_{tint}.png")
        ledge = _box(client, [hx * f * 1.06, hy * f * 1.06, 0.08],
                     [x, y, z + th], ROOF_RGBA)
        tex.apply(ledge, "roof.png")
        z += th
    return z


def _gabled_block(client, tex, x, y, hx, hy, h, tint, rng):
    """Low block with a pitched roof, built from two tilted slabs."""
    body = _box(client, [hx, hy, h / 2], [x, y, h / 2], PALETTE[tint])
    tex.apply(body, f"facade_{tint}.png")

    rise = min(1.6, max(0.7, hx * 0.7))
    slope = float(np.hypot(hx, rise))
    pitch = float(np.arctan2(rise, hx))
    thick = 0.09
    for sign in (-1.0, 1.0):
        orn = p.getQuaternionFromEuler([0.0, sign * pitch, 0.0])
        panel = _box(
            client, [slope / 2, hy * 1.03, thick],
            [x + sign * hx / 2.0, y, h + rise / 2.0],
            ROOF_RGBA, orientation=orn,
        )
        tex.apply(panel, "roof.png")
    # gable ends, so the roof doesn't look hollow from the side
    for sign in (-1.0, 1.0):
        _box(client, [hx, 0.06, rise / 2.0],
             [x, y + sign * hy, h + rise / 2.0], PALETTE[tint])
    return h + rise


def _round_tower(client, tex, x, y, hx, hy, h, tint):
    """Cylindrical tower with a slab roof."""
    r = min(hx, hy)
    body = _cylinder(client, r, h, [x, y, h / 2], PALETTE[tint])
    tex.apply(body, f"facade_{tint}.png")
    cap = _cylinder(client, r * 1.08, 0.2, [x, y, h + 0.1], ROOF_RGBA)
    tex.apply(cap, "roof.png")
    return h + 0.2


ARCHETYPES = (_slab_tower, _setback_tower, _gabled_block, _round_tower)


# ---------------------------------------------------------------------- props
def _tree(client, tex, x, y, rng):
    th = float(rng.uniform(1.6, 2.6))
    cr = float(rng.uniform(0.7, 1.15))
    _cylinder(client, 0.13, th, [x, y, th / 2], TRUNK_RGBA)
    canopy = _sphere(client, cr, [x, y, th + cr * 0.55], LEAF_RGBA)
    tex.apply(canopy, "foliage.png")
    return max(0.45, cr * 0.8)          # effective footprint radius


def _lamp_post(client, tex, x, y, rng):
    h = float(rng.uniform(2.6, 3.4))
    _cylinder(client, 0.07, h, [x, y, h / 2], POLE_RGBA)
    _sphere(client, 0.17, [x, y, h + 0.1], LAMP_RGBA, collide=False)
    return 0.3


def _parked_car(client, tex, x, y, rng):
    yaw = float(rng.uniform(0, np.pi))
    orn = p.getQuaternionFromEuler([0, 0, yaw])
    col = CAR_RGBA[int(rng.integers(0, len(CAR_RGBA)))]
    _box(client, [1.05, 0.48, 0.32], [x, y, 0.34], col, orientation=orn)
    _box(client, [0.55, 0.44, 0.26], [x, y, 0.90], [0.2, 0.22, 0.26, 1.0],
         orientation=orn)
    return 0.85


PROPS = (
    (_tree, 12),
    (_lamp_post, 8),
    (_parked_car, 6),
)


# ---------------------------------------------------------------------- world
def build_world(client, seed=C.WORLD_SEED, detail=None):
    """Create the environment.

    Returns a list of (x, y, hx, hy) footprints. This is ground truth used
    only for progress scoring -- the drone never reads it.
    """
    detail = (C.WORLD_DETAIL if detail is None else detail).lower()
    lite = detail == "lite"
    rng = np.random.default_rng(seed)          # layout: unchanged ordering
    look = np.random.default_rng(seed + 1)     # cosmetics only
    tex = _Textures(client)
    E = C.WORLD_HALF_EXTENT

    ground = _box(client, [E, E, 0.05], [0, 0, -0.05], [0.36, 0.37, 0.36, 1.0])
    tex.apply(ground, "ground.png")

    wall_h = 12.0   # tall enough that the drone cannot climb out
    for sx, sy, hx, hy in [(E, 0, 0.2, E), (-E, 0, 0.2, E),
                           (0, E, E, 0.2), (0, -E, E, 0.2)]:
        w = _box(client, [hx, hy, wall_h / 2], [sx, sy, wall_h / 2],
                 [0.52, 0.53, 0.54, 1.0])
        tex.apply(w, "wall.png")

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

        tint = len(placed) % len(PALETTE)
        # Short and squat reads better as a gabled block; tall and slim as a
        # tower. Pick within that constraint so the skyline stays plausible.
        # Draw from `look` unconditionally so lite and full agree on layout.
        r_shape, r_round, r_tier = look.random(), look.random(), look.random()
        if h < 4.0:
            build = _gabled_block if r_shape < 0.75 else _slab_tower
        elif min(hx, hy) > 2.4 and r_round < 0.35:
            build = _round_tower
        else:
            build = _setback_tower if r_tier < 0.5 else _slab_tower

        if lite:
            body = _box(client, [hx, hy, h / 2], [x, y, h / 2], PALETTE[tint])
            tex.apply(body, f"facade_{tint}.png")
        elif build is _gabled_block:
            build(client, tex, x, y, hx, hy, h, tint, look)
        else:
            build(client, tex, x, y, hx, hy, h, tint)

        placed.append((x, y, hx, hy))
        footprints.append((x, y, hx, hy))

    # ---- street props, spaced off the buildings and off the pad
    if lite:
        return footprints
    obstacles = list(placed)
    for make, count in PROPS:
        for _ in range(count):
            for _try in range(40):
                x = float(look.uniform(-E + 3, E - 3))
                y = float(look.uniform(-E + 3, E - 3))
                if abs(x) < 6.0 and abs(y) < 6.0:
                    continue
                clear = True
                for (px, py, phx, phy) in obstacles:
                    if (abs(x - px) < (phx + 2.2) and
                            abs(y - py) < (phy + 2.2)):
                        clear = False
                        break
                if not clear:
                    continue
                r = make(client, tex, x, y, look)
                obstacles.append((x, y, r, r))
                footprints.append((x, y, r, r))
                break

    return footprints
