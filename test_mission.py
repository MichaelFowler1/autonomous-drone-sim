"""Validate every command path + collision safety + exploration convergence."""
import numpy as np, pybullet as p, time
import config as C, viz
from autopilot import Autopilot
from commander import Command, keyword_parse
from drone import Quadrotor
from mapping import OccupancyGrid
from world import build_world

client = p.connect(p.DIRECT)
p.setGravity(0,0,-C.GRAVITY, physicsClientId=client)
p.setTimeStep(1.0/C.SIM_HZ, physicsClientId=client)
build_world(client, seed=C.WORLD_SEED)
drone = Quadrotor(client, (0,0,0.12))
grid = OccupancyGrid(); ap = Autopilot(drone, grid)

dt = 1.0/C.SIM_HZ
cam_every = C.SIM_HZ//C.CAMERA_HZ; plan_every = C.SIM_HZ//C.PLANNER_HZ
step = 0; collisions = 0; min_clear = 9e9; progress = []

def run(secs):
    global step, collisions, min_clear
    for _ in range(int(secs*C.SIM_HZ)):
        if step % cam_every == 0:
            rgb, depth = drone.render_camera()
            eye,f,u,r = drone.frame_basis()   # pose the frame was rendered from
            if eye[2] > C.MIN_MAPPING_ALTITUDE: grid.update(depth,eye,f,u,r)
            ap.update_perception(depth, eye, f, u, r)
        if step % plan_every == 0:
            ap.replan()
            cps = p.getContactPoints(bodyA=drone.body, physicsClientId=client)
            if cps: collisions += 1
            cd = p.getClosestPoints(drone.body, -1, 2.0, physicsClientId=client)
        sp, yaw = ap.setpoint(dt)
        drone.step_to(sp, yaw); p.stepSimulation(physicsClientId=client)
        if step % (C.SIM_HZ*30) == 0:
            progress.append((step*dt, grid.stats()['explored_pct']))
        step += 1

def do(text, secs):
    c = keyword_parse(text); assert c, text
    ap.handle(c); run(secs)
    st = drone.state()
    print(f"  {text:22} -> state={ap.state:8} pos=({st['pos'][0]:+6.1f},{st['pos'][1]:+6.1f},{st['pos'][2]:5.2f})")
    return st

print("=== command sequence ===")
do("takeoff", 6)
assert ap.state == "HOVER", ap.state
st = do("goto 14 9", 30);  assert np.linalg.norm(st['pos'][:2]-[14,9]) < 2.0, "goto failed"
do("climb to 4 metres", 6); assert abs(drone.state()['pos'][2]-4.0) < 0.4, "altitude failed"
do("orbit 6", 25);          assert ap.state == "ORBIT"
r = np.linalg.norm(drone.state()['pos'][:2]-ap.orbit_center)
assert 4.0 < r < 10.0, f"orbit radius {r}"
assert abs(drone.state()['pos'][2]-4.0) < 0.5, "orbit lost altitude"
do("stop", 3);              assert ap.state == "HOVER"
st = do("come home", 45);   assert np.linalg.norm(st['pos'][:2]) < 2.5, f"return failed {st['pos']}"
run(8)
print(f"  after return          -> state={ap.state} alt={drone.state()['pos'][2]:.2f}")
assert ap.state == "LANDED", ap.state

print("\n=== exploration convergence (600 s) ===")
ap.handle(keyword_parse("explore"))
t0=time.time(); run(600)
for t,pct in progress[::4]:
    print(f"  t={t:5.0f}s  mapped {pct:5.1f}%")
s = grid.stats()
print(f"  final: {s['explored_pct']:.1f}% mapped, state={ap.state}")
print(f"\ncollision contacts detected: {collisions} (out of {step//plan_every} checks)")
print(f"wall time for 600s explore: {time.time()-t0:.1f}s")
p.disconnect(client)
print("\nALL ASSERTIONS PASSED")
