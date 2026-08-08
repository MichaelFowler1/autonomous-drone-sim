"""A stand-in Colosseum RPC server, for tests. Not part of the simulator.

Lets the real `ColosseumCamera` be exercised end to end without Unreal Engine:
pose conversion, the RPC calls, image decode and the render thread all run for
real, and only the socket is replaced. What comes back is byte-for-byte the
shape of what Colosseum sends: a float array of planar metres for DepthPlanar,
and BGR bytes for Scene.

The geometry is computed analytically in NED using this module's own maths.
It deliberately never imports `camera_backends`, so a sign error in the
sim->NED conversion shows up as a wall in the wrong place instead of
cancelling out against itself.
"""
import sys
import types

import numpy as np

import config as C

SKY = 1.0e5     # what Unreal reports where a ray hits nothing

# Where each renderer samples within a pixel, as an offset from the centre.
CENTRES = (0.0, 0.0)             # Unreal, mapping.py, safety.py
PYBULLET_CORNERS = (-0.5, +0.5)  # measured from TINY_RENDERER


# --------------------------------------------------------------- ray geometry
def pixel_rays(offset=CENTRES):
    """Per-pixel ray directions in the camera frame, matching mapping.py.

    Each ray has a forward component of exactly 1, so the parameter t along it
    *is* the planar depth (distance along the optical axis, not radial range).
    """
    dx, dy = offset
    tan_v = np.tan(np.deg2rad(C.CAM_FOV) / 2.0)
    tan_h = tan_v * (C.CAM_WIDTH / C.CAM_HEIGHT)
    cols = np.arange(C.CAM_WIDTH)
    rows = np.arange(C.CAM_HEIGHT)
    ndc_x = (2.0 * (cols + 0.5 + dx) / C.CAM_WIDTH - 1.0) * tan_h
    ndc_y = (1.0 - 2.0 * (rows + 0.5 + dy) / C.CAM_HEIGHT) * tan_v
    return ndc_x[None, :], ndc_y[:, None]


def quat_to_matrix_independent(q):
    """Quaternion (x,y,z,w) -> rotation matrix.

    Written out separately from camera_backends on purpose: this stands in for
    Unreal's own maths, and a test that reuses the code under test to check
    itself proves nothing.
    """
    x, y, z, w = [float(v) for v in q]
    return np.array([
        [w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z],
    ])


def analytic_planar_depth(eye, R, plane_point, plane_normal, offset=CENTRES):
    """Planar depth of a plane, per pixel, for a camera with body->world R.

    R's columns are the camera axes in the *same* frame as eye and the plane:
    column 0 forward, column 1 right, column 2 down (the AirSim body
    convention). Returns +inf where the ray misses or points away.
    """
    ndc_x, ndc_y = pixel_rays(offset)
    fwd, right, down = R[:, 0], R[:, 1], R[:, 2]
    up = -down
    d = (fwd[None, None, :]
         + ndc_x[:, :, None] * right[None, None, :]
         + ndc_y[:, :, None] * up[None, None, :])
    n = np.asarray(plane_normal, dtype=np.float64)
    num = float(np.dot(n, np.asarray(plane_point, dtype=np.float64)
                       - np.asarray(eye, dtype=np.float64)))
    den = d @ n
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(np.abs(den) > 1e-12, num / den, np.inf)
    return np.where(t > 0, t, np.inf)


def camera_from_yaw_pitch(yaw_deg, pitch_deg):
    """(fwd, up, right) in sim frame, same construction as camera_basis()."""
    yaw, pitch = np.deg2rad(yaw_deg), np.deg2rad(pitch_deg)
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    fwd = Rz @ np.array([cp, 0.0, sp])
    up = Rz @ np.array([-sp, 0.0, cp])
    return fwd, up, np.cross(fwd, up)


# ------------------------------------------------- the airsim types we mimic
class Vector3r(object):
    def __init__(self, x_val=0.0, y_val=0.0, z_val=0.0):
        self.x_val, self.y_val, self.z_val = x_val, y_val, z_val


class Quaternionr(object):
    def __init__(self, x_val=0.0, y_val=0.0, z_val=0.0, w_val=1.0):
        self.x_val, self.y_val, self.z_val, self.w_val = x_val, y_val, z_val, w_val


class Pose(object):
    def __init__(self, position_val=None, orientation_val=None):
        self.position = position_val or Vector3r()
        self.orientation = orientation_val or Quaternionr()


class ImageRequest(object):
    def __init__(self, camera_name, image_type, pixels_as_float=False,
                 compress=True):
        self.camera_name = camera_name
        self.image_type = image_type
        self.pixels_as_float = pixels_as_float
        self.compress = compress


class ImageType(object):
    Scene = 0
    DepthPlanar = 1
    DepthPerspective = 2


class ImageResponse(object):
    pass


class FakeClient(object):
    """Pretends to be a Colosseum server holding one infinite wall.

    Works entirely in NED, from the pose handed to it over the "wire".
    """

    def __init__(self, plane_point_ned, plane_normal_ned):
        self.plane_point = np.asarray(plane_point_ned, dtype=np.float64)
        self.plane_normal = np.asarray(plane_normal_ned, dtype=np.float64)
        self.pose = None
        self.n_pose_calls = 0
        self.n_image_calls = 0

    def confirmConnection(self):
        return True

    def simSetVehiclePose(self, pose, ignore_collision, vehicle_name=''):
        self.pose = pose
        self.n_pose_calls += 1

    def depth_for_pose(self, pose):
        """Render from where the CAMERA is, not where the airframe is.

        settings.json mounts camera "0" `COLOSSEUM_CAM_OFFSET` forward of the
        vehicle origin, so real Unreal captures from there. The backend sits
        the body back by the same amount; the two cancel. Modelling the mount
        here is what keeps that cancellation under test -- drop it and the
        stand-in silently renders from the wrong place.
        """
        pos = np.array([pose.position.x_val, pose.position.y_val,
                        pose.position.z_val])
        q = (pose.orientation.x_val, pose.orientation.y_val,
             pose.orientation.z_val, pose.orientation.w_val)
        R = quat_to_matrix_independent(q)
        eye = pos + C.COLOSSEUM_CAM_OFFSET * R[:, 0]      # body x is forward
        d = analytic_planar_depth(eye, R, self.plane_point, self.plane_normal,
                                  CENTRES)
        return np.where(np.isfinite(d), d, SKY).astype(np.float32)

    def simGetImages(self, requests, vehicle_name='', external=False):
        self.n_image_calls += 1
        depth = self.depth_for_pose(self.pose)
        out = []
        for req in requests:
            r = ImageResponse()
            r.width, r.height = C.CAM_WIDTH, C.CAM_HEIGHT
            r.camera_name = req.camera_name
            r.image_type = req.image_type
            r.pixels_as_float = req.pixels_as_float
            r.compress = req.compress
            r.message = ""
            if req.image_type == ImageType.DepthPlanar:
                # Planar METRES, exactly as Colosseum sends them.
                r.image_data_float = depth.ravel().tolist()
                r.image_data_uint8 = b""
            else:
                bgr = np.zeros((C.CAM_HEIGHT, C.CAM_WIDTH, 3), np.uint8)
                bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2] = 200, 100, 30
                r.image_data_uint8 = bgr.tobytes()
                r.image_data_float = []
            out.append(r)
        return out


def install_fake_airsim(client):
    """Put a fake `airsim` module in sys.modules so ColosseumCamera imports it."""
    mod = types.ModuleType("airsim")
    mod.Vector3r = Vector3r
    mod.Quaternionr = Quaternionr
    mod.Pose = Pose
    mod.ImageRequest = ImageRequest
    mod.ImageType = ImageType
    mod.MultirotorClient = lambda *a, **k: client
    sys.modules["airsim"] = mod
    return mod
