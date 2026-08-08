"""Swappable onboard-camera backends.

The rest of the system only ever asks for two things:

    rgb    HxWx3 uint8, channel order RGB
    depth  HxW   float32, **planar metres** (distance along the optical axis,
           not radial range), saturated at C.CAM_FAR where nothing was hit

Anything that can produce those two arrays for a given world-frame camera pose
can be dropped in here. Two implementations ship:

  PyBulletCamera   the original TINY_RENDERER path, moved here unchanged
  ColosseumCamera  Unreal Engine 5 via Colosseum's RPC API (photorealistic)

Colosseum is a *renderer only*. PyBullet still owns the physics and the flight
controller; each frame we mirror the drone pose into Unreal and read an image
back. That keeps the verified controller intact and makes the heavy renderer
something you can switch off.

------------------------------------------------------------------- frames

This simulator is z-UP:            x forward, y left,  z up
AirSim / Colosseum is NED:         x north,   y east,  z DOWN

Those differ by a 180 degree rotation about the shared x axis, i.e. the
diagonal matrix diag(1, -1, -1). It is its own inverse, and its determinant is
+1, so it is a proper rotation and quaternions convert cleanly. Every position
and every orientation crossing the RPC boundary goes through `sim_to_ned_*` /
`ned_to_sim_*` below. Get this wrong and the map comes out mirrored or
upside down, which is why test_frames.py round-trips it.

--------------------------------------------------------------------- depth

PyBullet hands back a non-linear OpenGL depth buffer that has to be linearised
by hand. Colosseum's DepthPlanar is *already* planar metres. Do not linearise
it a second time. test_depth_agreement.py pins this down by reading the same
known-distance wall through both backends.
"""
import threading
import time

import numpy as np

import config as C

# Flip between this sim's z-up frame and AirSim's NED frame. Self-inverse.
_FLIP = np.diag([1.0, -1.0, -1.0])


# --------------------------------------------------------------------- frames
def sim_to_ned_position(p):
    """Sim-frame (x fwd, y left, z up) point -> NED (x north, y east, z down)."""
    return _FLIP @ np.asarray(p, dtype=np.float64)


def ned_to_sim_position(p):
    """NED point -> sim frame. `_FLIP` is its own inverse."""
    return _FLIP @ np.asarray(p, dtype=np.float64)


def sim_to_ned_rotation(R):
    """Body->world rotation in sim frame -> the same rotation in NED.

    Both the body and the world frame flip the same way, so this is a
    similarity transform: R_ned = F R_sim F.
    """
    return _FLIP @ np.asarray(R, dtype=np.float64) @ _FLIP


def ned_to_sim_rotation(R):
    return _FLIP @ np.asarray(R, dtype=np.float64) @ _FLIP


def basis_to_rotation(fwd, up, right):
    """Camera basis vectors -> a body->world rotation matrix (sim frame).

    Body axes are x forward, y left, z up, and `right` is -y, matching
    `Quadrotor.camera_basis()` where right = cross(fwd, up).
    """
    fwd = np.asarray(fwd, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    return np.column_stack([fwd, -right, up])


def rotation_to_basis(R):
    """Inverse of `basis_to_rotation`: returns (fwd, up, right)."""
    R = np.asarray(R, dtype=np.float64)
    fwd = R[:, 0]
    up = R[:, 2]
    right = -R[:, 1]
    return fwd, up, right


def rotation_to_quaternion(R):
    """Rotation matrix -> quaternion (x, y, z, w), Shepperd's method.

    Branching on the largest diagonal term keeps it well conditioned for
    rotations near 180 degrees, which the frame flip puts us close to.
    """
    R = np.asarray(R, dtype=np.float64)
    m00, m11, m22 = R[0, 0], R[1, 1], R[2, 2]
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif m00 > m11 and m00 > m22:
        s = np.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif m11 > m22:
        s = np.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    return q / np.linalg.norm(q)


def quaternion_to_rotation(q):
    """Quaternion (x, y, z, w) -> rotation matrix."""
    x, y, z, w = np.asarray(q, dtype=np.float64)
    n = np.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return np.eye(3)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def sim_basis_to_ned_pose(eye, fwd, up, right, origin_offset=None):
    """Camera pose in sim world frame -> (ned_position, ned_quaternion xyzw)."""
    eye = np.asarray(eye, dtype=np.float64)
    if origin_offset is not None:
        eye = eye - np.asarray(origin_offset, dtype=np.float64)
    pos = sim_to_ned_position(eye)
    quat = rotation_to_quaternion(sim_to_ned_rotation(
        basis_to_rotation(fwd, up, right)))
    return pos, quat


def ned_pose_to_sim_basis(pos, quat, origin_offset=None):
    """Inverse of `sim_basis_to_ned_pose` -> (eye, fwd, up, right)."""
    eye = ned_to_sim_position(pos)
    if origin_offset is not None:
        eye = eye + np.asarray(origin_offset, dtype=np.float64)
    fwd, up, right = rotation_to_basis(
        ned_to_sim_rotation(quaternion_to_rotation(quat)))
    return eye, fwd, up, right


# ---------------------------------------------------------------------- frame
class Frame(object):
    """One rendered frame plus the camera pose it was actually rendered from.

    The pose matters for the asynchronous backend: by the time the mapper gets
    a Unreal frame the drone has moved on, and integrating that image against
    the drone's *current* pose would smear the occupancy grid. Consumers should
    map using `frame.eye/fwd/up/right`, not a freshly sampled pose.
    """

    __slots__ = ("rgb", "depth", "eye", "fwd", "up", "right", "stamp")

    def __init__(self, rgb, depth, eye, fwd, up, right, stamp=None):
        self.rgb = rgb
        self.depth = depth
        self.eye = np.asarray(eye, dtype=np.float64)
        self.fwd = np.asarray(fwd, dtype=np.float64)
        self.up = np.asarray(up, dtype=np.float64)
        self.right = np.asarray(right, dtype=np.float64)
        self.stamp = time.time() if stamp is None else stamp

    @property
    def basis(self):
        return self.eye, self.fwd, self.up, self.right


class CameraBackend(object):
    """Interface every backend implements."""

    name = "base"
    synchronous = True   # False if render() returns a possibly-stale frame

    def render(self, eye, fwd, up, right):
        """Render from the given world-frame camera pose. Returns a Frame."""
        raise NotImplementedError

    def stats(self):
        return {}

    def close(self):
        pass


# ------------------------------------------------------------------- pybullet
class PyBulletCamera(CameraBackend):
    """The original TINY_RENDERER path. Math unchanged from drone.py."""

    name = "pybullet"
    synchronous = True

    def __init__(self, client, renderer=None):
        import pybullet as p
        self._p = p
        self.client = client
        self.renderer = p.ER_TINY_RENDERER if renderer is None else renderer
        self._n_frames = 0

    def render(self, eye, fwd, up, right, width=None, height=None):
        """Render from a pose. `width`/`height` override the mapping camera.

        The override exists for vision calls, which want detail; the flight
        loop keeps the small frame it needs. Same pose and same FOV either
        way, so a point picked out in a high-resolution frame refers to the
        same direction in the small one -- which is what lets a target found
        by the model be looked up in the low-resolution depth image.
        """
        p = self._p
        width = C.CAM_WIDTH if width is None else int(width)
        height = C.CAM_HEIGHT if height is None else int(height)
        view = p.computeViewMatrix(
            cameraEyePosition=list(eye),
            cameraTargetPosition=list(np.asarray(eye) + np.asarray(fwd)),
            cameraUpVector=list(up),
        )
        aspect = width / height
        proj = p.computeProjectionMatrixFOV(
            fov=C.CAM_FOV, aspect=aspect, nearVal=C.CAM_NEAR, farVal=C.CAM_FAR)
        w, h, rgba, depth_buf, _ = p.getCameraImage(
            width, height,
            viewMatrix=view, projectionMatrix=proj,
            renderer=self.renderer,
            flags=p.ER_NO_SEGMENTATION_MASK,
            lightDirection=C.CAM_LIGHT_DIR,
            lightAmbientCoeff=C.CAM_LIGHT_AMBIENT,
            lightDiffuseCoeff=C.CAM_LIGHT_DIFFUSE,
            lightSpecularCoeff=C.CAM_LIGHT_SPECULAR,
            physicsClientId=self.client,
        )
        rgb = np.reshape(np.array(rgba, dtype=np.uint8), (h, w, 4))[:, :, :3]
        zbuf = np.reshape(np.array(depth_buf, dtype=np.float32), (h, w))
        # OpenGL's depth buffer is non-linear; convert to planar metres.
        near, far = C.CAM_NEAR, C.CAM_FAR
        depth = far * near / (far - (far - near) * zbuf)
        self._n_frames += 1
        return Frame(rgb, depth.astype(np.float32), eye, fwd, up, right)

    def stats(self):
        return dict(backend=self.name, frames=self._n_frames, stale_s=0.0)


# ------------------------------------------------------------------ colosseum
def colosseum_horizontal_fov():
    """Unreal's FOVAngle is HORIZONTAL; C.CAM_FOV is vertical. Convert.

    Feeding the vertical number straight into settings.json silently narrows
    the view, which shows up as an occupancy grid that is subtly too small in
    azimuth. mapping.py derives its per-pixel ray directions from C.CAM_FOV as
    a vertical FOV, so Unreal has to be told the matching horizontal one.
    """
    tan_v = np.tan(np.deg2rad(C.CAM_FOV) / 2.0)
    tan_h = tan_v * (C.CAM_WIDTH / C.CAM_HEIGHT)
    return float(np.rad2deg(2.0 * np.arctan(tan_h)))


def colosseum_settings():
    """The settings.json Colosseum needs to match this sim's camera.

    Camera "0" is mounted at the vehicle origin with zero rotation on purpose:
    the 0.13 m forward offset and the 8 degree down-pitch live in
    `Quadrotor.camera_basis()`, shared by both backends. Mirroring the *camera*
    pose (not the airframe pose) into simSetVehiclePose then makes the two
    renderers geometrically identical by construction.
    """
    cap = [
        {
            "ImageType": t,
            "Width": C.CAM_WIDTH,
            "Height": C.CAM_HEIGHT,
            "FOV_Degrees": round(colosseum_horizontal_fov(), 4),
        }
        for t in (0, 1)          # Scene, DepthPlanar
    ]
    return {
        "SeeDocsAt": "https://microsoft.github.io/AirSim/settings/",
        "SettingsVersion": 1.2,
        "SimMode": "Multirotor",
        "ViewMode": "NoDisplay",
        "ClockSpeed": 1.0,
        "Vehicles": {
            C.COLOSSEUM_VEHICLE: {
                "VehicleType": "SimpleFlight",
                "AutoCreate": True,
                "EnableCollisionPassthrogh": True,
                "Cameras": {
                    C.COLOSSEUM_CAMERA: {
                        "CaptureSettings": cap,
                        # Forward of the body by the same amount the backend
                        # sits the body back, so the two cancel and the camera
                        # ends up exactly where the sim's camera_basis() says,
                        # with the airframe behind it instead of in shot.
                        "X": C.COLOSSEUM_CAM_OFFSET, "Y": 0.0, "Z": 0.0,
                        "Pitch": 0.0, "Roll": 0.0, "Yaw": 0.0,
                    }
                },
            }
        },
    }


class ColosseumCamera(CameraBackend):
    """Photorealistic frames from Unreal Engine 5 over Colosseum's RPC API.

    Rendering runs on a background thread. `render()` drops off the latest
    requested pose and immediately returns the most recent completed frame, so
    the 240 Hz control loop never waits on Unreal. That is the whole point:
    a blocking RPC in the control loop would wreck the timing the collision-
    free guarantee rests on.

    The first frame is fetched synchronously, before the drone arms, so there
    is always something real to hand back.
    """

    name = "colosseum"
    synchronous = False

    def __init__(self, ip=None, port=None, vehicle=None, camera=None,
                 timeout=None, origin_offset=None, max_fps=None,
                 async_render=True):
        try:
            import airsim
        except ImportError as exc:      # pragma: no cover - env dependent
            raise ImportError(
                "The Colosseum Python client is not installed. From a "
                "Colosseum checkout run:\n"
                "    pip install -e PythonClient\n"
                "(it imports as `airsim`). See README for the full setup."
            ) from exc

        self._airsim = airsim
        self.ip = C.COLOSSEUM_IP if ip is None else ip
        self.port = C.COLOSSEUM_PORT if port is None else port
        self.vehicle = C.COLOSSEUM_VEHICLE if vehicle is None else vehicle
        self.camera = C.COLOSSEUM_CAMERA if camera is None else camera
        self.timeout = C.COLOSSEUM_TIMEOUT if timeout is None else timeout
        self.origin_offset = np.asarray(
            C.COLOSSEUM_ORIGIN_OFFSET if origin_offset is None
            else origin_offset, dtype=np.float64)
        self.max_fps = C.COLOSSEUM_MAX_FPS if max_fps is None else max_fps

        self.client = airsim.MultirotorClient(
            ip=self.ip, port=self.port, timeout_value=self.timeout)
        self.client.confirmConnection()

        self._requests = [
            airsim.ImageRequest(self.camera, airsim.ImageType.Scene,
                                False, False),
            airsim.ImageRequest(self.camera, airsim.ImageType.DepthPlanar,
                                True, False),
        ]

        self._lock = threading.Lock()
        self._pose = None            # latest requested (eye, fwd, up, right)
        self._frame = None           # latest completed Frame
        self._stop = threading.Event()
        self._thread = None
        self._async = async_render
        self._n_frames = 0
        self._last_render_s = 0.0
        self.error = None

    # ---------------------------------------------------------------- decode
    def _decode_scene(self, resp):
        h, w = resp.height, resp.width
        buf = np.frombuffer(resp.image_data_uint8, dtype=np.uint8)
        if buf.size == 0:
            raise RuntimeError(
                "Colosseum returned an empty Scene image. Usually means the "
                "Unreal PIE session is paused or the camera name is wrong.")
        chans = buf.size // max(1, (h * w))
        img = buf.reshape(h, w, chans)[:, :, :3]
        rgb = img[:, :, ::-1]        # Colosseum hands back BGR
        return np.ascontiguousarray(rgb, dtype=np.uint8)

    def _decode_depth(self, resp):
        h, w = resp.height, resp.width
        d = np.array(resp.image_data_float, dtype=np.float32)
        if d.size != h * w:
            raise RuntimeError(
                f"DepthPlanar returned {d.size} floats, expected {h * w}. "
                "Check that ImageType 1 is listed in CaptureSettings.")
        depth = d.reshape(h, w)
        # ALREADY planar metres -- deliberately no linearisation here. Only
        # clamp the sky/no-hit values so the far plane behaves like PyBullet's.
        depth = np.nan_to_num(depth, nan=C.CAM_FAR,
                              posinf=C.CAM_FAR, neginf=C.CAM_FAR)
        np.minimum(depth, C.CAM_FAR, out=depth)
        return depth

    def _check_shape(self, rgb, depth):
        want = (C.CAM_HEIGHT, C.CAM_WIDTH)
        if depth.shape != want or rgb.shape[:2] != want:
            raise RuntimeError(
                f"Colosseum returned {rgb.shape[:2]} rgb / {depth.shape} depth "
                f"but config wants {want}. Set Width/Height in settings.json "
                f"to {C.CAM_WIDTH}x{C.CAM_HEIGHT} (see "
                "`python camera_backends.py --settings`).")

    # ---------------------------------------------------------------- render
    def _render_once(self, eye, fwd, up, right):
        """Mirror the pose into Unreal and pull one frame back. Blocking."""
        airsim = self._airsim
        t0 = time.time()
        # Sit the airframe back along the view direction so its own mesh isn't
        # the only thing in frame. Verified against a real Blocks build: with
        # zero offset the vehicle body fills the shot.
        body_eye = (np.asarray(eye, dtype=np.float64)
                    - C.COLOSSEUM_CAM_OFFSET * np.asarray(fwd, dtype=np.float64))
        pos, quat = sim_basis_to_ned_pose(body_eye, fwd, up, right,
                                          self.origin_offset)
        pose = airsim.Pose(
            airsim.Vector3r(float(pos[0]), float(pos[1]), float(pos[2])),
            airsim.Quaternionr(float(quat[0]), float(quat[1]),
                               float(quat[2]), float(quat[3])),
        )
        self.client.simSetVehiclePose(pose, True, self.vehicle)
        responses = self.client.simGetImages(self._requests, self.vehicle)
        if len(responses) < 2:
            raise RuntimeError(
                f"Expected 2 image responses, got {len(responses)}.")
        rgb = self._decode_scene(responses[0])
        depth = self._decode_depth(responses[1])
        self._check_shape(rgb, depth)
        self._last_render_s = time.time() - t0
        self._n_frames += 1
        return Frame(rgb, depth, eye, fwd, up, right)

    def _worker(self):
        min_dt = 0.0 if not self.max_fps else 1.0 / float(self.max_fps)
        while not self._stop.is_set():
            t0 = time.time()
            with self._lock:
                pose = self._pose
            if pose is None:
                time.sleep(0.002)
                continue
            try:
                frame = self._render_once(*pose)
            except Exception as exc:            # keep flying on a bad frame
                if self.error is None:
                    print(f"[camera] Colosseum render failed: {exc}")
                self.error = exc
                time.sleep(0.05)
                continue
            self.error = None
            with self._lock:
                self._frame = frame
            lag = min_dt - (time.time() - t0)
            if lag > 0:
                self._stop.wait(lag)

    def render(self, eye, fwd, up, right):
        pose = (np.array(eye, dtype=np.float64), np.array(fwd, dtype=np.float64),
                np.array(up, dtype=np.float64), np.array(right, dtype=np.float64))
        with self._lock:
            self._pose = pose
            frame = self._frame

        if frame is None:
            # First call: block once so we never hand back a fabricated frame.
            frame = self._render_once(eye, fwd, up, right)
            with self._lock:
                self._frame = frame
            if self._async and self._thread is None:
                self._thread = threading.Thread(
                    target=self._worker, name="colosseum-render", daemon=True)
                self._thread.start()
            return frame

        if not self._async:
            frame = self._render_once(eye, fwd, up, right)
            with self._lock:
                self._frame = frame
        return frame

    def stats(self):
        with self._lock:
            frame = self._frame
        return dict(
            backend=self.name,
            frames=self._n_frames,
            last_render_s=round(self._last_render_s, 4),
            stale_s=0.0 if frame is None else round(time.time() - frame.stamp, 4),
            error=None if self.error is None else str(self.error),
        )

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


# -------------------------------------------------------------------- factory
def make_camera(client, backend=None, fallback=True):
    """Build the configured backend.

    Falls back to PyBullet when Colosseum is unreachable, so the repo still
    runs standalone with no Unreal install.
    """
    backend = (C.CAMERA_BACKEND if backend is None else backend).lower()
    if backend == "pybullet":
        return PyBulletCamera(client)
    if backend == "colosseum":
        try:
            cam = ColosseumCamera()
            print(f"[camera] Colosseum backend connected "
                  f"({C.COLOSSEUM_IP}:{C.COLOSSEUM_PORT})")
            return cam
        except Exception as exc:
            if not fallback:
                raise
            print(f"[camera] Colosseum unavailable ({exc.__class__.__name__}: "
                  f"{exc}); falling back to the PyBullet renderer.")
            return PyBulletCamera(client)
    raise ValueError(
        f"Unknown CAMERA_BACKEND {backend!r}; expected 'pybullet' or "
        "'colosseum'.")


if __name__ == "__main__":
    import json
    import sys

    if "--settings" in sys.argv:
        print(json.dumps(colosseum_settings(), indent=2))
    else:
        print(f"vertical FOV   {C.CAM_FOV:.3f} deg  (config)")
        print(f"horizontal FOV {colosseum_horizontal_fov():.3f} deg  "
              f"(-> settings.json FOV_Degrees)")
        print("\nRun with --settings to print a full settings.json.")
