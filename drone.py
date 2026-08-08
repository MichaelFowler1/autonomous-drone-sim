"""Quadrotor rigid body, cascaded flight controller, and onboard RGB-D camera."""
import numpy as np
import pybullet as p

import camera_backends
import config as C


def _vee(S):
    """Inverse of the skew-symmetric hat map."""
    return np.array([S[2, 1], S[0, 2], S[1, 0]])


def _normalize(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.array([0.0, 0.0, 1.0])


class Quadrotor:
    """A 4-motor quadrotor in X configuration.

    Body frame: x forward, y left, z up.
    Motor layout (viewed from above, x up the page):

        m0 (FL, CW)      m1 (FR, CCW)
                 \\      /
                  \\    /
                   drone
                  /    \\
                 /      \\
        m3 (RL, CCW)     m2 (RR, CW)
    """

    def __init__(self, client, start_pos=(0.0, 0.0, 0.15)):
        self.client = client
        d = C.ARM_LENGTH / np.sqrt(2.0)
        self.motor_pos = np.array([
            [d,  d, 0.0],    # m0 front-left
            [d, -d, 0.0],    # m1 front-right
            [-d, -d, 0.0],   # m2 rear-right
            [-d,  d, 0.0],   # m3 rear-left
        ])
        spin = np.array([1.0, -1.0, 1.0, -1.0])  # +1 = CW rotor

        kt = C.TORQUE_TO_THRUST
        # [T, tau_x, tau_y, tau_z] = MIX @ [f0, f1, f2, f3]
        self.MIX = np.array([
            np.ones(4),
            self.motor_pos[:, 1],       # tau_x =  sum(y_i * f_i)
            -self.motor_pos[:, 0],      # tau_y = -sum(x_i * f_i)
            kt * spin,                  # tau_z =  kt * sum(c_i * f_i)
        ])
        self.MIX_INV = np.linalg.inv(self.MIX)

        self.body = self._spawn(start_pos)
        self.i_vel = np.zeros(3)
        self.dt = 1.0 / C.SIM_HZ
        self.last_motors = np.zeros(4)
        self.armed = False
        self._camera = None       # render backend, built lazily
        self.last_frame = None

    # ------------------------------------------------------------------ setup
    def _spawn(self, pos):
        col = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=[0.12, 0.12, 0.04],
            physicsClientId=self.client)
        vis = p.createVisualShape(
            p.GEOM_BOX, halfExtents=[0.12, 0.12, 0.04],
            rgbaColor=[0.12, 0.12, 0.14, 1.0], physicsClientId=self.client)
        body = p.createMultiBody(
            baseMass=C.MASS,
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis,
            basePosition=list(pos),
            physicsClientId=self.client,
        )
        p.changeDynamics(
            body, -1,
            localInertiaDiagonal=list(C.INERTIA),
            linearDamping=0.0,
            angularDamping=0.0,
            physicsClientId=self.client,
        )
        # small visual markers for the arms so orientation is readable
        for i, mp in enumerate(self.motor_pos):
            color = [0.9, 0.2, 0.2, 1] if i < 2 else [0.2, 0.2, 0.9, 1]
            v = p.createVisualShape(p.GEOM_SPHERE, radius=0.045,
                                    rgbaColor=color,
                                    physicsClientId=self.client)
            p.createMultiBody(baseMass=0, baseVisualShapeIndex=v,
                              basePosition=[0, 0, -10],
                              physicsClientId=self.client)
        return body

    # ------------------------------------------------------------------ state
    def state(self):
        pos, quat = p.getBasePositionAndOrientation(
            self.body, physicsClientId=self.client)
        vel, omega_w = p.getBaseVelocity(self.body, physicsClientId=self.client)
        R = np.array(p.getMatrixFromQuaternion(quat)).reshape(3, 3)
        pos = np.array(pos)
        vel = np.array(vel)
        omega_body = R.T @ np.array(omega_w)
        rpy = np.array(p.getEulerFromQuaternion(quat))
        return dict(pos=pos, vel=vel, R=R, quat=quat,
                    omega_body=omega_body, rpy=rpy, yaw=rpy[2])

    # ------------------------------------------------------------- controller
    def control(self, pos_sp, yaw_sp=0.0, vel_ff=None):
        """Cascaded geometric controller -> 4 motor thrusts (N)."""
        st = self.state()
        pos, vel, R = st["pos"], st["vel"], st["R"]

        # --- position loop -> velocity setpoint
        v_sp = C.KP_POS * (np.asarray(pos_sp) - pos)
        if vel_ff is not None:
            v_sp = v_sp + vel_ff
        xy = np.linalg.norm(v_sp[:2])
        if xy > C.MAX_SPEED_XY:
            v_sp[:2] *= C.MAX_SPEED_XY / xy
        v_sp[2] = np.clip(v_sp[2], -C.MAX_SPEED_Z, C.MAX_SPEED_Z)

        # --- velocity loop -> desired acceleration
        e_v = v_sp - vel
        self.i_vel = np.clip(self.i_vel + e_v * self.dt,
                             -C.VEL_I_LIMIT, C.VEL_I_LIMIT)
        a_sp = C.KP_VEL * e_v + C.KI_VEL * self.i_vel
        a_des = a_sp + np.array([0.0, 0.0, C.GRAVITY])
        a_des += C.LINEAR_DRAG * vel / C.MASS      # drag feed-forward

        # --- tilt limit
        a_des[2] = max(a_des[2], 0.5 * C.GRAVITY)
        max_xy = a_des[2] * np.tan(C.MAX_TILT)
        n_xy = np.linalg.norm(a_des[:2])
        if n_xy > max_xy:
            a_des[:2] *= max_xy / n_xy

        # --- desired attitude
        zb_des = _normalize(a_des)
        thrust = C.MASS * float(np.dot(a_des, R[:, 2]))

        xc = np.array([np.cos(yaw_sp), np.sin(yaw_sp), 0.0])
        yb_des = np.cross(zb_des, xc)
        if np.linalg.norm(yb_des) < 1e-6:          # gimbal-ish degeneracy
            yb_des = np.cross(zb_des, np.array([0.0, 1.0, 0.0]))
        yb_des = _normalize(yb_des)
        xb_des = np.cross(yb_des, zb_des)
        R_des = np.column_stack([xb_des, yb_des, zb_des])

        # --- attitude loop (SO(3)) -> body rate setpoint
        e_R = 0.5 * _vee(R_des.T @ R - R.T @ R_des)
        omega_sp = -C.KP_ATT * e_R

        # --- rate loop -> body torques
        e_w = omega_sp - st["omega_body"]
        Iw = C.INERTIA * st["omega_body"]
        tau = C.INERTIA * (C.KP_RATE * e_w) + np.cross(st["omega_body"], Iw)

        # --- mixer
        wrench = np.array([thrust, tau[0], tau[1], tau[2]])
        motors = self.MIX_INV @ wrench
        motors = np.clip(motors, 0.0, C.MAX_MOTOR_THRUST)
        self.last_motors = motors
        return motors

    def apply_motors(self, motors):
        """Push motor thrusts into the physics engine."""
        for i, f in enumerate(motors):
            p.applyExternalForce(
                self.body, -1,
                forceObj=[0.0, 0.0, float(f)],
                posObj=list(self.motor_pos[i]),
                flags=p.LINK_FRAME,
                physicsClientId=self.client,
            )
        spin = np.array([1.0, -1.0, 1.0, -1.0])
        yaw_torque = float(C.TORQUE_TO_THRUST * np.dot(spin, motors))
        p.applyExternalTorque(
            self.body, -1,
            torqueObj=[0.0, 0.0, yaw_torque],
            flags=p.LINK_FRAME,
            physicsClientId=self.client,
        )
        # aerodynamic drag
        vel = np.array(p.getBaseVelocity(
            self.body, physicsClientId=self.client)[0])
        p.applyExternalForce(
            self.body, -1,
            forceObj=list(-C.LINEAR_DRAG * vel),
            posObj=list(p.getBasePositionAndOrientation(
                self.body, physicsClientId=self.client)[0]),
            flags=p.WORLD_FRAME,
            physicsClientId=self.client,
        )

    def step_to(self, pos_sp, yaw_sp=0.0):
        self.apply_motors(self.control(pos_sp, yaw_sp))

    # ----------------------------------------------------------------- camera
    def camera_basis(self):
        """Return (eye, forward, up, right) in world coordinates."""
        st = self.state()
        R = st["R"]
        eye = st["pos"] + R @ np.array([0.13, 0.0, 0.01])
        cp, sp_ = np.cos(C.CAM_PITCH), np.sin(C.CAM_PITCH)
        fwd = _normalize(R @ np.array([cp, 0.0, sp_]))
        up = _normalize(R @ np.array([-sp_, 0.0, cp]))
        up = _normalize(up - np.dot(up, fwd) * fwd)
        right = np.cross(fwd, up)
        return eye, fwd, up, right

    @property
    def camera(self):
        """The render backend, built on first use.

        Lazy so that constructing a Quadrotor never reaches out to Unreal --
        only a drone that actually renders pays that cost.
        """
        if self._camera is None:
            self._camera = camera_backends.make_camera(self.client)
        return self._camera

    def render_frame(self, renderer=None):
        """Render and return the full Frame (image plus the pose it used)."""
        cam = self.camera
        if renderer is not None and isinstance(
                cam, camera_backends.PyBulletCamera):
            cam.renderer = renderer
        self.last_frame = cam.render(*self.camera_basis())
        return self.last_frame

    def render_camera(self, renderer=None):
        """Render the onboard camera. Returns (rgb HxWx3 uint8, depth HxW metres)."""
        f = self.render_frame(renderer)
        return f.rgb, f.depth

    def render_vision(self):
        """A higher-resolution RGB frame from the same pose, for a vision model.

        Separate from `render_camera()` on purpose. The mapping camera runs
        10x a second and 160x120 is all the ray tracer needs; upscaling that
        for a model just gives it a blocky mess. This renders only when you
        ask to look at something, so the flight loop pays nothing for it.

        Falls back to the ordinary frame on a backend that can't resize --
        Colosseum's resolution is fixed in settings.json.
        """
        cam = self.camera
        basis = self.camera_basis()
        try:
            return cam.render(*basis, width=C.VISION_WIDTH,
                              height=C.VISION_HEIGHT).rgb
        except TypeError:
            return cam.render(*basis).rgb

    def frame_basis(self):
        """The camera basis the most recent frame was rendered from.

        Identical to `camera_basis()` for the synchronous PyBullet renderer.
        For Colosseum the newest frame is a few tens of milliseconds old, and
        mapping it against the drone's *current* pose would smear the grid --
        so mapping should pair a frame with this, not with a fresh pose.
        """
        if self.last_frame is None:
            return self.camera_basis()
        return self.last_frame.basis

    def camera_stats(self):
        """Backend stats, or {} if nothing ever rendered. Never builds one."""
        return {} if self._camera is None else self._camera.stats()

    def close_camera(self):
        if self._camera is not None:
            self._camera.close()
            self._camera = None
