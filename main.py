"""Autonomous exploring drone -- entry point.

    python main.py                 # GUI, type commands in the terminal
    python main.py --auto          # GUI, starts exploring immediately
    python main.py --headless -d 90 --script "takeoff;explore"
"""
import argparse
import time

import numpy as np
import pybullet as p

import config as C
import viz
import vision
from autopilot import Autopilot, LANDED
from commander import Command, Commander, keyword_parse
from drone import Quadrotor
from mapping import OccupancyGrid
from world import build_world


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--headless", action="store_true", help="no PyBullet GUI")
    ap.add_argument("--no-windows", action="store_true", help="no OpenCV windows")
    ap.add_argument("--auto", action="store_true", help="takeoff and explore on start")
    ap.add_argument("-d", "--duration", type=float, default=0.0,
                    help="stop after N simulated seconds (0 = run forever)")
    ap.add_argument("--seed", type=int, default=C.WORLD_SEED)
    ap.add_argument("--script", type=str, default="",
                    help="semicolon-separated commands to run at start")
    ap.add_argument("--snapshot", type=str, default="",
                    help="save a map+camera PNG on exit")
    ap.add_argument("--realtime", action="store_true", default=None,
                    help="pace the sim to wall-clock (default: on with GUI)")
    return ap.parse_args()


def main():
    args = parse_args()
    gui = not args.headless
    realtime = gui if args.realtime is None else args.realtime
    windows = gui and not args.no_windows and viz.cv2 is not None

    client = p.connect(p.GUI if gui else p.DIRECT)
    p.setGravity(0, 0, -C.GRAVITY, physicsClientId=client)
    p.setTimeStep(1.0 / C.SIM_HZ, physicsClientId=client)
    p.setRealTimeSimulation(0, physicsClientId=client)
    if gui:
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=client)
        # The GUI window renders flat out and will happily take the whole GPU.
        # That starves a local language model sharing the card: command parsing
        # measured 0.4 s with the GPU idle and 20.6 s with this window open.
        # Shadows are the expensive part and buy nothing here.
        if not C.GUI_SHADOWS:
            p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 0,
                                       physicsClientId=client)
        p.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW, 0,
                                   physicsClientId=client)
        p.configureDebugVisualizer(p.COV_ENABLE_DEPTH_BUFFER_PREVIEW, 0,
                                   physicsClientId=client)
        p.configureDebugVisualizer(p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, 0,
                                   physicsClientId=client)
        p.resetDebugVisualizerCamera(28, 50, -38, [0, 0, 2], physicsClientId=client)

    build_world(client, seed=args.seed)
    drone = Quadrotor(client, (0.0, 0.0, 0.12))
    grid = OccupancyGrid()
    ap_ = Autopilot(drone, grid)

    cmdr = Commander()
    if not args.headless:
        cmdr.start(context_fn=ap_.context)

    pending = []
    if args.auto:
        pending += [Command("takeoff", say="Taking off."),
                    Command("explore", say="Exploring.")]
    for token in filter(None, (s.strip() for s in args.script.split(";"))):
        c = keyword_parse(token)
        if c:
            pending.append(c)

    dt = 1.0 / C.SIM_HZ
    cam_every = max(1, int(C.SIM_HZ / C.CAMERA_HZ))
    plan_every = max(1, int(C.SIM_HZ / C.PLANNER_HZ))
    viz_every = max(1, int(C.SIM_HZ / 15))

    rgb = depth = None
    step = 0
    t_wall = time.time()
    print("[sim] running. commands: takeoff / explore / goto X Y / orbit R / "
          "what do you see / status / home / land / quit")

    try:
        while True:
            sim_t = step * dt
            if args.duration and sim_t >= args.duration:
                break

            # ---- commands
            cmd = pending.pop(0) if pending else cmdr.poll()
            if cmd is not None:
                if cmd.action == "quit":
                    break
                if cmd.action == "look":
                    print("[drone] " + cmdr.llm.describe_view(
                        drone.render_vision()))
                elif cmd.action == "seek":
                    # Vision picks the destination; from here down it is an
                    # ordinary waypoint, so the planner and the safety guards
                    # stay in charge of actually getting there.
                    #
                    # The model looks at a high-resolution frame but answers in
                    # normalized coordinates, so its answer is resolution-free
                    # and can be looked up in the small mapping depth image.
                    rgb, depth = drone.render_camera()
                    eye, fwd, up, right = drone.frame_basis()
                    target = str(cmd.args.get("target", "")).strip()
                    goal, note = vision.seek(cmdr.llm, target,
                                             drone.render_vision(), depth,
                                             eye, fwd, up, right)
                    if goal is None:
                        print(f"[drone] Can't head for that -- {note}")
                    else:
                        print(f"[drone] Found {note}")
                        ap_.handle(Command("goto",
                                           {"x": float(goal[0]), "y": float(goal[1]),
                                            "z": float(goal[2])},
                                           say=None))
                else:
                    ap_.handle(cmd)

            # ---- perception
            if step % cam_every == 0:
                rgb, depth = drone.render_camera()
                # Pair the image with the pose it was rendered from, not a
                # fresh one -- an async renderer's newest frame is already a
                # little old, and mixing the two smears the map.
                eye, fwd, up, right = drone.frame_basis()
                if eye[2] > C.MIN_MAPPING_ALTITUDE:
                    grid.update(depth, eye, fwd, up, right)
                ap_.update_perception(depth, eye, fwd, up, right)

            # ---- planning
            if step % plan_every == 0:
                ap_.replan()

            # ---- control + physics
            sp, yaw = ap_.setpoint(dt)
            drone.step_to(sp, yaw)
            p.stepSimulation(physicsClientId=client)

            # ---- display
            if windows and step % viz_every == 0:
                viz.show(grid, ap_, rgb, depth)

            if realtime:
                target = t_wall + sim_t
                lag = target - time.time()
                if lag > 0:
                    time.sleep(lag)
            step += 1
    except KeyboardInterrupt:
        print("\n[sim] interrupted")
    finally:
        s = grid.stats()
        pos = drone.state()["pos"]
        print(f"[sim] stopped after {step * dt:.1f}s | state={ap_.state} | "
              f"pos=({pos[0]:+.1f},{pos[1]:+.1f},{pos[2]:.1f}) | "
              f"map {s['explored_pct']:.1f}% explored "
              f"({s['free']} free, {s['occupied']} occupied)")
        if args.snapshot and viz.cv2 is not None and rgb is not None:
            import numpy as _np
            mv = viz.map_view(grid, ap_)
            cv = viz.camera_view(rgb, depth)
            h = max(mv.shape[0], cv.shape[0])
            def _pad(im):
                out = _np.zeros((h, im.shape[1], 3), _np.uint8)
                out[:im.shape[0]] = im
                return out
            viz.cv2.imwrite(args.snapshot, _np.hstack([_pad(mv), _pad(cv)]))
            print(f"[sim] snapshot -> {args.snapshot}")
        cs = drone.camera_stats()
        if cs and cs.get("backend") != "pybullet":
            print(f"[camera] {cs}")
        drone.close_camera()
        cmdr.stop()
        if windows:
            viz.close()
        p.disconnect(client)


if __name__ == "__main__":
    main()
