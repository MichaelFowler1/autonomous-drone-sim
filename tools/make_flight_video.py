"""Fly a mission and record the four-panel video used in the README.

    python tools/make_flight_video.py [--seconds 90] [--fast]

Four synchronised views of the same flight:

    cinematic chase  |  occupancy map
    onboard RGB      |  onboard depth

The chase view is rendered through cinematic.py -- supersampled, with sky,
aerial perspective, depth of field and a grade. The other three are exactly
what the drone works from, deliberately unretouched: the point of the panel
is that the tidy map on the right is built from the small noisy frames below
it.

Outputs docs/images/flight.mp4 (H.264) and docs/images/flight.gif (palette
optimised for GitHub, which will not play an mp4 inline).
"""
import argparse
import os
import subprocess
import sys
import time

import cv2
import numpy as np
import pybullet as p

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cinematic                              # noqa: E402
import config as C                            # noqa: E402
import viz                                    # noqa: E402
from autopilot import Autopilot               # noqa: E402
from commander import keyword_parse           # noqa: E402
from drone import Quadrotor                   # noqa: E402
from mapping import OccupancyGrid             # noqa: E402
from world import build_world                 # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "images")
PANEL_W, PANEL_H = 384, 288          # 4:3, matching the camera
BAR = 30
INK = (36, 35, 34)
PAPER = (246, 245, 242)


def fit(img, w=PANEL_W, h=PANEL_H, pad=(28, 27, 26)):
    """Scale into w x h preserving aspect, letterboxing the remainder.

    The occupancy map is square and the panels are 4:3; stretching it to fit
    made the city look ovoid and the drone's heading marker wrong.
    """
    ih, iw = img.shape[:2]
    s = min(w / iw, h / ih)
    nw, nh = max(1, int(round(iw * s))), max(1, int(round(ih * s)))
    interp = cv2.INTER_NEAREST if s >= 1 else cv2.INTER_AREA
    out = np.full((h, w, 3), pad, np.uint8)
    r = cv2.resize(img, (nw, nh), interpolation=interp)
    y, x = (h - nh) // 2, (w - nw) // 2
    out[y:y + nh, x:x + nw] = r
    return out


def panel(img, title, note=""):
    """Fit an image into a panel and put a caption strip under it."""
    if img.shape[1] != PANEL_W or img.shape[0] != PANEL_H:
        img = fit(img)
    bar = np.full((BAR, PANEL_W, 3), PAPER, np.uint8)
    cv2.putText(bar, title, (8, 20), cv2.FONT_HERSHEY_DUPLEX, 0.45, INK, 1,
                cv2.LINE_AA)
    if note:
        (tw, _), _ = cv2.getTextSize(note, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        cv2.putText(bar, note, (PANEL_W - tw - 8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 118, 116), 1,
                    cv2.LINE_AA)
    return np.vstack([img, bar])


def depth_view(depth):
    d = np.clip(depth / C.CAM_MAX_RANGE, 0, 1)
    return cv2.applyColorMap((255 * (1 - d)).astype(np.uint8),
                             cv2.COLORMAP_TURBO)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=90.0,
                    help="simulated seconds to fly")
    ap.add_argument("--fps", type=int, default=20, help="playback fps")
    ap.add_argument("--capture-hz", type=float, default=5.0,
                    help="frames captured per simulated second")
    ap.add_argument("--supersample", type=int, default=2)
    ap.add_argument("--gif-seconds", type=float, default=10.0,
                    help="how much of the video the README gif shows")
    ap.add_argument("--gif-fps", type=int, default=9)
    ap.add_argument("--gif-scale", type=float, default=0.40)
    ap.add_argument("--fast", action="store_true",
                    help="quick preview: no supersampling, fewer frames")
    args = ap.parse_args()
    if args.fast:
        args.supersample, args.capture_hz, args.seconds = 1, 3.0, 30.0

    os.makedirs(OUT, exist_ok=True)
    cid = p.connect(p.DIRECT)
    p.setGravity(0, 0, -C.GRAVITY, physicsClientId=cid)
    p.setTimeStep(1.0 / C.SIM_HZ, physicsClientId=cid)
    build_world(cid, seed=C.WORLD_SEED)
    drone = Quadrotor(cid, (0.0, 0.0, 0.12))
    grid = OccupancyGrid()
    auto = Autopilot(drone, grid)
    auto.handle(keyword_parse("takeoff"))
    auto.handle(keyword_parse("explore"))

    dt = 1.0 / C.SIM_HZ
    cam_every = C.SIM_HZ // C.CAMERA_HZ
    plan_every = C.SIM_HZ // C.PLANNER_HZ
    grab_every = max(1, int(C.SIM_HZ / args.capture_hz))
    total = int(args.seconds * C.SIM_HZ)

    frames, chase, collisions = [], None, 0
    rgb = np.zeros((C.CAM_HEIGHT, C.CAM_WIDTH, 3), np.uint8)
    depth = np.full((C.CAM_HEIGHT, C.CAM_WIDTH), C.CAM_FAR, np.float32)
    t_start = time.time()

    for step in range(total):
        if step % cam_every == 0:
            rgb, depth = drone.render_camera()
            e, f, u, r = drone.frame_basis()
            if e[2] > C.MIN_MAPPING_ALTITUDE:
                grid.update(depth, e, f, u, r)
            auto.update_perception(depth, e, f, u, r)
        if step % plan_every == 0:
            auto.replan()
            if p.getContactPoints(bodyA=drone.body, physicsClientId=cid):
                collisions += 1
        sp, yaw = auto.setpoint(dt)
        drone.step_to(sp, yaw)
        p.stepSimulation(physicsClientId=cid)

        if step % grab_every:
            continue

        st = drone.state()
        eye, tgt, chase = cinematic.chase_camera(st["pos"], st["yaw"], chase)
        shot, zbuf = cinematic.render(cid, eye, tgt, PANEL_W, PANEL_H,
                                      supersample=args.supersample)
        shot = cinematic.grade(shot, zbuf)

        t = step * dt
        s = grid.stats()
        top = np.hstack([
            panel(shot, "CHASE CAMERA", f"t = {t:5.1f} s"),
            panel(viz.map_view(grid, auto, scale=2), "MAP IT BUILT",
                  f"{s['explored_pct']:4.1f}% mapped"),
        ])
        bot = np.hstack([
            panel(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), "ONBOARD RGB",
                  f"{C.CAM_WIDTH}x{C.CAM_HEIGHT}"),
            panel(depth_view(depth), "ONBOARD DEPTH", "metres"),
        ])
        frames.append(np.vstack([top, bot]))

        if len(frames) % 25 == 0:
            done = (step + 1) / total
            el = time.time() - t_start
            print(f"  {len(frames):4d} frames | t={t:6.1f}s | "
                  f"{s['explored_pct']:4.1f}% mapped | "
                  f"eta {el / max(done, 1e-6) - el:5.0f}s")

    drone.close_camera()
    p.disconnect(cid)

    h, w = frames[0].shape[:2]
    print(f"\n  {len(frames)} frames at {w}x{h}, {collisions} collision contacts")

    raw = os.path.join(OUT, "_frames.mp4")
    vw = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
    for fr in frames:
        vw.write(fr)
    vw.release()

    mp4 = os.path.join(OUT, "flight.mp4")
    gif = os.path.join(OUT, "flight.gif")
    try:
        # Re-encode to H.264 so it plays everywhere, then build a palette
        # optimised GIF -- GitHub will not play an mp4 inline in a README.
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", raw,
                        "-c:v", "libx264", "-crf", "23", "-preset", "slow",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", mp4],
                       check=True)
        # The GIF is the README's inline preview, not the whole film: GitHub
        # won't play an mp4 inline, and a full-length loop at this size runs to
        # tens of megabytes. Take the opening stretch, drop the frame rate and
        # halve the resolution; the mp4 keeps everything.
        pal = os.path.join(OUT, "_pal.png")
        vf = f"fps={args.gif_fps},scale={int(w * args.gif_scale)}:-1:flags=lanczos"
        clip = ["-t", str(args.gif_seconds)]
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", raw] + clip
                       + ["-vf", f"{vf},palettegen=stats_mode=diff", pal],
                       check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", raw] + clip
                       + ["-i", pal, "-lavfi",
                          f"{vf}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3",
                          gif], check=True)
        os.remove(pal)
        os.remove(raw)
        for f_ in (mp4, gif):
            print(f"  {os.path.basename(f_):14} {os.path.getsize(f_)/1e6:5.2f} MB")
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        os.replace(raw, mp4)
        print(f"  ffmpeg unavailable ({exc}); kept {mp4} only")


if __name__ == "__main__":
    main()
