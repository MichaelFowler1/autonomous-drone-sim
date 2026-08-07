import numpy as np, pybullet as p, pybullet_data, config as C
from drone import Quadrotor

cid = p.connect(p.DIRECT)
p.setGravity(0,0,-C.GRAVITY, physicsClientId=cid)
p.setTimeStep(1.0/C.SIM_HZ, physicsClientId=cid)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
q = Quadrotor(cid, (0,0,0.15))

def fly(sp, yaw, secs):
    for _ in range(int(secs*C.SIM_HZ)):
        q.step_to(np.array(sp), yaw)
        p.stepSimulation(physicsClientId=cid)
    return q.state()

st = fly([0,0,2.0], 0.0, 6)
print("hover  -> pos %s  vel|%.3f|  rpy(deg) %s" % (
    np.round(st['pos'],3), np.linalg.norm(st['vel']), np.round(np.rad2deg(st['rpy']),2)))
print("        motors:", np.round(q.last_motors,3), " total %.2f N (weight %.2f N)" % (q.last_motors.sum(), C.MASS*C.GRAVITY))

st = fly([6,-4,3.0], 0.0, 12)
print("goto   -> pos %s  err %.3f m" % (np.round(st['pos'],3), np.linalg.norm(st['pos']-np.array([6,-4,3.0]))))

st = fly([6,-4,3.0], np.deg2rad(90), 6)
print("yaw90  -> yaw %.2f deg  pos err %.3f" % (np.rad2deg(st['yaw']), np.linalg.norm(st['pos']-np.array([6,-4,3.0]))))

# axis-sign sanity: tilting the thrust vector toward +x needs positive pitch
q2 = Quadrotor(cid, (0,0,2.0))
for _ in range(60):
    q2.step_to(np.array([20.0,0,2.0]), 0.0); p.stepSimulation(physicsClientId=cid)
s2 = q2.state()
assert s2['rpy'][1] > 0 and s2['vel'][0] > 0, 'pitch/x sign wrong'
print("accel +x -> pitch %+.2f deg (expect positive), vx %+.2f (expect positive)" % (np.rad2deg(s2['rpy'][1]), s2['vel'][0]))

q3 = Quadrotor(cid, (0,0,2.0))
for _ in range(60):
    q3.step_to(np.array([0,20.0,2.0]), 0.0); p.stepSimulation(physicsClientId=cid)
s3 = q3.state()
assert s3['rpy'][0] < 0 and s3['vel'][1] > 0, 'roll/y sign wrong'
print("accel +y -> roll  %+.2f deg (expect negative), vy %+.2f (expect positive)" % (np.rad2deg(s3['rpy'][0]), s3['vel'][1]))

rgb, depth = q.render_camera()
print("camera -> rgb", rgb.shape, rgb.dtype, "depth", depth.shape, "range %.2f..%.2f m" % (depth.min(), depth.max()))
p.disconnect(cid)
