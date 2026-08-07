# Autonomous exploring drone

A quadrotor that takes off, explores an unknown environment on its own using
only its onboard camera, builds a map as it goes, and takes plain-English
commands while it flies.

![snapshot](demo_snapshot.png)

*Left: the map the drone built from scratch — grey is confirmed free, red is
obstacle, dark is still unknown, the star is its current goal. Right: the
onboard RGB and depth camera. The drone has never been told where anything is.*

## Quick start

```bash
pip install -r requirements.txt
python main.py --auto
```

Three windows open: the PyBullet 3D view, the live occupancy map, and the
onboard camera. Type commands into the terminal while it flies.

```
takeoff              land               stop
explore              go to 12 -7        orbit 6
climb to 5 metres    come home          status
what do you see      quit
```

Everything works with no API key using a keyword parser. Set
`ANTHROPIC_API_KEY` and you get real natural language ("head over to that
cluster of buildings in the northeast and circle it") plus `what do you see`,
which sends the actual camera frame to a vision model.

Other ways to run it:

```bash
python main.py                                   # GUI, wait for your commands
python main.py --headless -d 300 --script "takeoff;explore"
python main.py --auto --snapshot run.png         # save the map on exit
```

## How it works

Four layers, each one running at its own rate.

**Flight controller — 240 Hz.** A real cascaded controller, not a "move the box"
cheat. Position → velocity → attitude → body rates → four individual motor
thrusts, mixed through an X-configuration mixer and applied to a PyBullet rigid
body. The attitude loop is the standard SO(3) geometric controller. Hover holds
to about 4 mm; waypoints track to 3 mm.

**Perception — 10 Hz.** A body-mounted RGB-D camera, pitched down 8°. The depth
image is collapsed into a virtual laser scan (only near-horizontal rays, and
only hits above 0.4 m, so the floor isn't mistaken for a wall) and ray-traced
into a log-odds occupancy grid: free along the beam, occupied at the endpoint.

**Exploration and planning — 2 Hz.** Frontier cells are known-free cells that
touch unknown space. They get clustered, scored by `size − distance`, and the
best reachable one becomes the goal. A* over the inflated grid finds a route
(unknown cells are passable but cost more), then string-pulling reduces it to a
handful of waypoints. When no reachable frontier is left, the area is mapped and
the drone reports and holds.

**Safety — every control step.** Two independent guards, because the map can be
stale but the camera never is. The map guard truncates any setpoint before the
first inflated obstacle and adds a repulsion push from nearby walls; the camera
guard cancels forward motion outright if the live depth image shows something
inside 1.3 m. A watchdog notices when the drone stops making progress,
blacklists the current goal, and climbs to try to clear whatever is pinning it.

## Files

| File | What's in it |
|---|---|
| `main.py` | Entry point and the main loop |
| `config.py` | Every tunable parameter |
| `drone.py` | Rigid-body quadrotor, mixer, controller, camera |
| `mapping.py` | Depth → virtual scan → log-odds occupancy grid |
| `exploration.py` | Frontier detection, clustering, scoring |
| `planning.py` | A*, string-pulling, waypoint following |
| `safety.py` | Reactive obstacle guards |
| `autopilot.py` | Mission state machine |
| `commander.py` | Natural-language → structured commands |
| `world.py` | Procedural building layout |
| `viz.py` | Map and camera windows |
| `test_flight.py` | Controller checks: hover, tracking, axis signs |
| `test_mission.py` | Full command sequence, collisions, exploration convergence |

## Verified behaviour

`python test_mission.py` runs the whole thing headless and asserts on the
results. Current numbers on the default world:

- Hover error 4 mm, waypoint error 3 mm, yaw error < 0.1°
- Every command reaches its target state; return-to-home lands within 0.6 m
- **Zero collision contacts** over a full 600-second autonomous exploration
- Explores until no frontiers remain, ending around 60% of the *grid* — which
  is roughly 90% of the reachable area, since a third of the grid lies outside
  the boundary walls and building interiors are never visible
- Runs about 9× faster than real time headless

## Tuning

Most of what you'd want to change is in `config.py`. `MAX_SPEED_XY` and
`CRUISE_ALTITUDE` change how it flies; `MAP_RES` trades map detail against CPU;
`FRONTIER_SIZE_WEIGHT` shifts it between "sweep the nearby area thoroughly" and
"go after the biggest unexplored region". `BODY_RADIUS` sets how much clearance
it keeps from walls.

## Where this goes next

The interfaces are deliberately narrow, so pieces can be swapped out:

- **Photorealistic camera** — replace the PyBullet renderer in
  `drone.render_camera()` with Colosseum/AirSim on UE5. Nothing else changes.
- **Learned exploration** — `exploration.py` returns a goal; swap the frontier
  heuristic for a trained policy and keep the rest.
- **Real hardware path** — replace the controller and physics with PX4 SITL over
  MAVLink; the mapping, planning and command layers sit on top unchanged.
- **3D mapping** — the grid is 2D at flight altitude. A voxel grid or Octomap
  would let it fly over things instead of around them.
