# Handoff prompt for Claude Code

## Step 0 — move the project somewhere permanent first

The project currently lives in a Cowork session folder, which is not a good
long-term home. Before starting, copy it out. In PowerShell:

```powershell
# find the folder (Claude is a packaged app, so AppData\Roaming redirects here)
$src = Get-ChildItem "$env:LOCALAPPDATA\Packages\Claude_*\LocalCache\Roaming\Claude\local-agent-mode-sessions" -Recurse -Filter "drone_ai" -Directory | Select-Object -First 1
$src.FullName                      # confirm it found the right one
Copy-Item $src.FullName "$env:USERPROFILE\drone_ai" -Recurse
cd "$env:USERPROFILE\drone_ai"
git init && git add -A && git commit -m "Working PyBullet exploring drone"
claude
```

Then paste the prompt below.

---

## The prompt

```
I have a working autonomous drone simulator in this folder. I want you to add a
photorealistic camera to it. Read README.md first — it explains the architecture.

WHAT ALREADY WORKS (don't rebuild any of this):

A quadrotor in PyBullet that takes off, explores unknown terrain on its own from
onboard camera only, builds an occupancy map, avoids obstacles, and accepts plain
English commands. ~1900 lines across 11 modules. Verified state:

  - Hover error 4mm, waypoint error 3mm, yaw error <0.1 degrees
  - Zero collision contacts over 600s of autonomous exploration
  - Exploration terminates cleanly when no frontiers remain (~90% of reachable area)
  - Runs ~9x faster than real time headless

Run `python test_flight.py` and `python test_mission.py` before you change
anything, so you have a baseline. Both must still pass when you're done.

THE TASK: swap the PyBullet renderer for a photorealistic one.

The whole rest of the system talks to the camera through exactly two methods in
drone.py, which is the only seam you need:

    Quadrotor.render_camera()  -> (rgb HxWx3 uint8, depth HxW float32 in metres)
    Quadrotor.camera_basis()   -> (eye, forward, up, right) as world-frame vectors

If a new backend returns those in the same units and conventions, mapping.py,
safety.py, autopilot.py and viz.py all keep working untouched. Build it as a
swappable backend (config flag CAMERA_BACKEND = "pybullet" | "colosseum") so I can
A/B the two and fall back when the heavy renderer isn't running.

USE COLOSSEUM (the maintained AirSim successor, github.com/CodexLabsLLC/Colosseum).
Its main branch targets Unreal Engine 5.2 and it exposes a Python RPC API. Plan:

  1. Add camera_backends.py with a PyBulletCamera class (move the existing code
     there unchanged) and a ColosseumCamera class behind the same interface.
  2. ColosseumCamera pulls frames via the RPC client:
        client.simGetImages([
            ImageRequest("0", ImageType.Scene, False, False),
            ImageRequest("0", ImageType.DepthPlanar, True, False)])
  3. Keep PyBullet as the physics/controller. Colosseum is the *renderer* only —
     mirror the drone pose into it each frame with simSetVehiclePose. This keeps
     my verified flight controller and lets me drop the renderer if it's slow.

FOUR THINGS THAT WILL BITE YOU — handle them explicitly and write tests:

  a) COORDINATE FRAMES. AirSim/Colosseum uses NED (x north, y east, z DOWN).
     My sim is z-UP with x forward, y left. Every pose going in and every vector
     coming out needs conversion. Write a unit test that round-trips a pose
     through the conversion and asserts it returns unchanged. Getting this
     wrong will look like "the drone maps everything upside down".

  b) DEPTH UNITS. PyBullet returns a non-linear OpenGL depth buffer that
     drone.py linearizes by hand. Colosseum's DepthPlanar is ALREADY planar
     metres. Do not double-convert. Assert that a known-distance wall reads the
     same value through both backends — that's the test that proves the swap
     is correct.

  c) FRAME RATE. UE5 over RPC will be far slower than 10 Hz TINY_RENDERER.
     Decouple it: run the render on a background thread and let the mapper
     consume the most recent frame. The 240 Hz control loop must never block
     on a render call. If it does, the flight controller degrades and my
     collision-free guarantee is gone.

  d) MY GPU IS A 3080 WITH 10GB. A UE5 scene will use roughly 4-6GB. That's
     fine, but it means: don't also try to run a local 7B vision model at fp16
     (needs ~14GB). If you add local VLM inference, use 4-bit quantization, or
     keep the vision calls on the API like commander.py already does.

DELIVERABLES:
  - camera_backends.py with both backends behind one interface
  - config flag to switch, defaulting to pybullet so the repo still runs standalone
  - setup notes in README for installing Colosseum + UE5.2 on Windows
  - the frame-conversion and depth-units tests described above
  - test_flight.py and test_mission.py still passing on the pybullet backend

Work incrementally and commit at each step. Show me the depth-agreement test
result before you move on — that's the one that tells us the swap actually worked.
```

---

## If you'd rather go the other direction

Two alternatives worth knowing about, both better for *training* than for
photorealism-with-classical-navigation:

- **NVIDIA Isaac Sim** — GPU physics *and* RTX rendering, built for massively
  parallel RL (thousands of drones on one GPU). The most capable option, and the
  natural choice if the goal shifts from "pretty camera" to "train a policy".
  10GB of VRAM is workable but tight for heavy scenes.
- **Aerial Gym / DiffAero** — purpose-built parallel quadrotor RL frameworks.
  Much lighter than Isaac Sim if RL is the actual goal.

To point Claude Code at RL instead, replace THE TASK section with: keep the
simulator as the environment, wrap it in a Gymnasium interface with the
occupancy grid and drone state as observation and a coverage-gain reward, and
train PPO to replace the frontier heuristic in exploration.py.
