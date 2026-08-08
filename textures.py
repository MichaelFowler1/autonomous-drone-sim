"""Procedurally generated textures for the world.

Written to PNGs next to this module on first run, then loaded by PyBullet.
Generating them rather than shipping image files keeps the repo self-contained
and lets the palette follow config instead of a fixed asset.

TINY_RENDERER samples textures, so these show up in the drone's own camera
feed, not just the GUI view. That matters: the RGB frame is what gets sent to
the vision model for `what do you see`, and a textured facade gives it
something to actually describe.
"""
import os

import numpy as np

try:
    import cv2
except ImportError:                     # textures are optional, colours aren't
    cv2 = None

TEX_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "textures")
SIZE = 256


def _rng(seed):
    return np.random.default_rng(seed)


def _noise(shape, rng, amount=12.0):
    return rng.normal(0.0, amount, shape)


def _save(name, img):
    path = os.path.join(TEX_DIR, name)
    cv2.imwrite(path, np.clip(img, 0, 255).astype(np.uint8))
    return path


def _facade(base_bgr, seed, lit_fraction=0.35):
    """A building face: window grid on a tinted wall, some windows lit."""
    rng = _rng(seed)
    img = np.zeros((SIZE, SIZE, 3), np.float32)
    img[:, :] = base_bgr
    img += _noise((SIZE, SIZE, 1), rng, 6.0)

    cols, rows = 6, 8
    mx, my = SIZE // (cols * 4), SIZE // (rows * 4)
    cw, ch = SIZE // cols, SIZE // rows
    for r in range(rows):
        for c in range(cols):
            x0, y0 = c * cw + mx, r * ch + my
            x1, y1 = (c + 1) * cw - mx, (r + 1) * ch - my
            if rng.random() < lit_fraction:
                col = np.array([168.0, 202.0, 232.0])      # warm lit glass
            else:
                # Reflective, not a black hole: unlit glass still bounces sky.
                col = np.array([104.0, 108.0, 112.0])
            img[y0:y1, x0:x1] = col + _noise((y1 - y0, x1 - x0, 1), rng, 8.0)
            # sill
            img[y1:y1 + 2, x0:x1] = np.array(base_bgr) * 0.75
    # floor bands
    for r in range(1, rows):
        img[r * ch - 1:r * ch + 1, :] = np.array(base_bgr) * 0.8
    return img


def _asphalt(seed=1):
    """Ground: dark aggregate with faint lane markings."""
    rng = _rng(seed)
    img = np.zeros((SIZE, SIZE, 3), np.float32)
    img[:, :] = (118.0, 121.0, 118.0)
    img += _noise((SIZE, SIZE, 1), rng, 14.0)
    # speckle of lighter aggregate
    n = SIZE * SIZE // 40
    ys = rng.integers(0, SIZE, n)
    xs = rng.integers(0, SIZE, n)
    img[ys, xs] += rng.uniform(10, 45, (n, 1))
    # a pale dashed line so motion reads clearly in the camera feed
    for y in range(0, SIZE, 48):
        img[y:y + 3, 8:40] = (176.0, 176.0, 170.0)
    return img


def _roofing(seed=2):
    """Flat-roof gravel with seams."""
    rng = _rng(seed)
    img = np.zeros((SIZE, SIZE, 3), np.float32)
    img[:, :] = (124.0, 127.0, 131.0)
    img += _noise((SIZE, SIZE, 1), rng, 16.0)
    for x in range(0, SIZE, 32):
        img[:, x:x + 2] = (102.0, 105.0, 109.0)
    return img


def _concrete(seed=3):
    """Boundary wall: poured concrete panels."""
    rng = _rng(seed)
    img = np.zeros((SIZE, SIZE, 3), np.float32)
    img[:, :] = (128.0, 130.0, 132.0)
    img += _noise((SIZE, SIZE, 1), rng, 9.0)
    for x in range(0, SIZE, 64):
        img[:, x:x + 2] = (104.0, 106.0, 108.0)
    img[SIZE - 6:, :] = (96.0, 98.0, 100.0)          # grime along the base
    return img


def _foliage(seed=4):
    """Tree canopy: mottled green."""
    rng = _rng(seed)
    img = np.zeros((SIZE, SIZE, 3), np.float32)
    img[:, :] = (46.0, 92.0, 44.0)
    img += _noise((SIZE, SIZE, 3), rng, 22.0)
    n = SIZE * SIZE // 24
    ys = rng.integers(0, SIZE, n)
    xs = rng.integers(0, SIZE, n)
    img[ys, xs] += rng.uniform(-30, 40, (n, 1))
    return img


# Facade tints, BGR because that is what cv2 writes.
FACADE_TINTS = [
    (104, 112, 178),    # brick red
    (176, 144, 110),    # steel blue
    (132, 178, 202),    # sandstone
    (138, 162, 126),    # green glass
    (166, 146, 158),    # violet grey
    (138, 160, 180),    # tan
]


def generate(force=False):
    """Create the texture PNGs if they aren't there. Returns {name: path}.

    Returns an empty dict when OpenCV isn't available, in which case the world
    falls back to flat colours and everything still runs.
    """
    if cv2 is None:
        return {}
    os.makedirs(TEX_DIR, exist_ok=True)
    out = {}

    def need(name):
        path = os.path.join(TEX_DIR, name)
        out[name] = path
        return force or not os.path.exists(path)

    for i, tint in enumerate(FACADE_TINTS):
        name = f"facade_{i}.png"
        if need(name):
            _save(name, _facade(tint, seed=100 + i))

    if need("ground.png"):
        _save("ground.png", _asphalt())
    if need("roof.png"):
        _save("roof.png", _roofing())
    if need("wall.png"):
        _save("wall.png", _concrete())
    if need("foliage.png"):
        _save("foliage.png", _foliage())
    return out


if __name__ == "__main__":
    made = generate(force=True)
    print(f"wrote {len(made)} textures to {TEX_DIR}")
    for k in sorted(made):
        print("  ", k)
