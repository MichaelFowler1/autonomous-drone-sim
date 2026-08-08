"""Render the images used in the README.

Run from the project root:  python tools/make_docs_images.py

Everything here is generated from the simulator itself -- no screenshots, no
hand-editing -- so the pictures can be regenerated after any change and can't
quietly drift away from what the code actually does.
"""
import os
import subprocess
import sys

import cv2
import numpy as np
import pybullet as p

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config as C          # noqa: E402
import viz                  # noqa: E402
from autopilot import Autopilot            # noqa: E402
from commander import keyword_parse        # noqa: E402
from drone import Quadrotor                # noqa: E402
from mapping import OccupancyGrid          # noqa: E402
from world import build_world              # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "images")
os.makedirs(OUT, exist_ok=True)

INK = (32, 32, 34)
PAPER = (247, 246, 243)


def save(name, img):
    path = os.path.join(OUT, name)
    cv2.imwrite(path, img)
    print(f"  {name:28} {img.shape[1]}x{img.shape[0]}")
    return path


def caption_bar(img, title, subtitle="", h=64):
    """Caption below the image rather than over it.

    Overlaid text was unreadable: these renders have a white sky at the top,
    and the map view already draws its own HUD there.
    """
    bar = np.full((h, img.shape[1], 3), PAPER, np.uint8)
    cv2.line(bar, (0, 0), (bar.shape[1], 0), (218, 216, 212), 1)
    cv2.putText(bar, title, (14, 26), cv2.FONT_HERSHEY_DUPLEX, 0.62, INK, 1,
                cv2.LINE_AA)
    if subtitle:
        cv2.putText(bar, subtitle, (14, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (108, 106, 104), 1, cv2.LINE_AA)
    return np.vstack([img, bar])


def shot(cid, eye, target, w=960, h=620, fov=60):
    v = p.computeViewMatrix(eye, target, [0, 0, 1])
    pr = p.computeProjectionMatrixFOV(fov, w / h, 0.1, 200)
    _, _, rgba, _, _ = p.getCameraImage(
        w, h, viewMatrix=v, projectionMatrix=pr,
        renderer=p.ER_TINY_RENDERER, flags=p.ER_NO_SEGMENTATION_MASK,
        lightDirection=C.CAM_LIGHT_DIR, lightAmbientCoeff=C.CAM_LIGHT_AMBIENT,
        lightDiffuseCoeff=C.CAM_LIGHT_DIFFUSE,
        lightSpecularCoeff=C.CAM_LIGHT_SPECULAR, physicsClientId=cid)
    rgb = np.reshape(np.array(rgba, np.uint8), (h, w, 4))[:, :, :3]
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


# --------------------------------------------------------------------- hero
def make_hero():
    cid = p.connect(p.DIRECT)
    p.setGravity(0, 0, -C.GRAVITY, physicsClientId=cid)
    build_world(cid, seed=C.WORLD_SEED)
    d = Quadrotor(cid, (0, 0, 0.12))
    p.resetBasePositionAndOrientation(d.body, [4, -6, 3.0], [0, 0, 0, 1],
                                      physicsClientId=cid)
    img = shot(cid, [26, -24, 15], [1, -2, 3])
    p.disconnect(cid)
    return save("hero.png", img)


# --------------------------------------------- the world, before and after
def make_world_before_after():
    """Render the original box world from the baseline commit, beside today's.

    Pulling the old module out of git rather than describing it keeps the
    comparison honest -- this is literally the code that shipped before.
    """
    old_path = os.path.join(ROOT, "tools", "_world_baseline.py")
    try:
        src = subprocess.check_output(
            ["git", "show", "da48ed7:world.py"], cwd=ROOT, text=True)
    except Exception as exc:
        print(f"  (skipping before/after: {exc})")
        return None
    with open(old_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(src)

    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import _world_baseline as old_world     # noqa: E402

    eye, tgt = [26, -24, 15], [1, -2, 3]
    cid = p.connect(p.DIRECT)
    p.setGravity(0, 0, -C.GRAVITY, physicsClientId=cid)
    old_world.build_world(cid, seed=C.WORLD_SEED)
    before = shot(cid, eye, tgt, w=780, h=520)
    p.disconnect(cid)

    cid = p.connect(p.DIRECT)
    p.setGravity(0, 0, -C.GRAVITY, physicsClientId=cid)
    build_world(cid, seed=C.WORLD_SEED)
    after = shot(cid, eye, tgt, w=780, h=520)
    p.disconnect(cid)

    os.remove(old_path)
    before = caption_bar(before, "BEFORE",
                         "18 coloured boxes on a grey plane")
    after = caption_bar(after, "AFTER",
                        "same seed, same building footprints -- four building "
                        "types, textures, trees, lamp posts, parked cars")
    return save("world-before-after.png", np.hstack([before, after]))


# ------------------------------------------------- what the drone works from
def make_onboard():
    cid = p.connect(p.DIRECT)
    p.setGravity(0, 0, -C.GRAVITY, physicsClientId=cid)
    p.setTimeStep(1.0 / C.SIM_HZ, physicsClientId=cid)
    build_world(cid, seed=C.WORLD_SEED)
    d = Quadrotor(cid, (0, 0, 0.12))
    for _ in range(int(9 * C.SIM_HZ)):
        d.step_to(np.array([9.0, -7.0, 2.4]), np.deg2rad(120))
        p.stepSimulation(physicsClientId=cid)

    lo, depth = d.render_camera()
    hi = d.render_vision()

    S = 3
    rgb_big = cv2.cvtColor(
        cv2.resize(lo, (lo.shape[1] * S, lo.shape[0] * S),
                   interpolation=cv2.INTER_NEAREST), cv2.COLOR_RGB2BGR)
    dn = np.clip(depth / C.CAM_MAX_RANGE, 0, 1)
    dep_big = cv2.resize(
        cv2.applyColorMap((255 * (1 - dn)).astype(np.uint8), cv2.COLORMAP_TURBO),
        (depth.shape[1] * S, depth.shape[0] * S),
        interpolation=cv2.INTER_NEAREST)
    vis_big = cv2.cvtColor(cv2.resize(hi, (lo.shape[1] * S, lo.shape[0] * S),
                                      interpolation=cv2.INTER_AREA),
                           cv2.COLOR_RGB2BGR)

    panels = [
        caption_bar(rgb_big, "RGB  160 x 120",
                    "what the mapper reads, 10x a second"),
        caption_bar(dep_big, "DEPTH  160 x 120",
                    "metres, ray-traced into the occupancy grid"),
        caption_bar(vis_big, f"VISION  {C.VISION_WIDTH} x {C.VISION_HEIGHT}",
                    "rendered only when a model needs to look"),
    ]
    d.close_camera()
    p.disconnect(cid)
    return save("onboard-camera.png", np.hstack(panels))


# ------------------------------------------------------ exploration over time
def make_exploration():
    cid = p.connect(p.DIRECT)
    p.setGravity(0, 0, -C.GRAVITY, physicsClientId=cid)
    p.setTimeStep(1.0 / C.SIM_HZ, physicsClientId=cid)
    build_world(cid, seed=C.WORLD_SEED)
    d = Quadrotor(cid, (0, 0, 0.12))
    g = OccupancyGrid()
    ap = Autopilot(d, g)
    ap.handle(keyword_parse("takeoff"))
    ap.handle(keyword_parse("explore"))

    dt = 1.0 / C.SIM_HZ
    cam = C.SIM_HZ // C.CAMERA_HZ
    pl = C.SIM_HZ // C.PLANNER_HZ
    marks = [60, 180, 360, 600]
    panels, step, collisions = [], 0, 0

    for t_end in marks:
        while step < int(t_end * C.SIM_HZ):
            if step % cam == 0:
                _, dep = d.render_camera()
                e, f, u, r = d.frame_basis()
                if e[2] > C.MIN_MAPPING_ALTITUDE:
                    g.update(dep, e, f, u, r)
                ap.update_perception(dep, e, f, u, r)
            if step % pl == 0:
                ap.replan()
                if p.getContactPoints(bodyA=d.body, physicsClientId=cid):
                    collisions += 1
            sp, yaw = ap.setpoint(dt)
            d.step_to(sp, yaw)
            p.stepSimulation(physicsClientId=cid)
            step += 1
        m = viz.map_view(g, ap, scale=2)
        panels.append(caption_bar(
            m, f"t = {t_end} s",
            f"{g.stats()['explored_pct']:.1f}% of the grid mapped"))

    print(f"  (exploration render: {collisions} collision contacts)")
    d.close_camera()
    p.disconnect(cid)
    top = np.hstack(panels[:2])
    bot = np.hstack(panels[2:])
    return save("exploration.png", np.vstack([top, bot]))


if __name__ == "__main__":
    print("rendering docs images ->", OUT)
    make_hero()
    make_world_before_after()
    make_onboard()
    make_exploration()
    print("done")
