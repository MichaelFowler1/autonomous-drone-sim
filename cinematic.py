"""Offline cinematic rendering, for stills and video only.

Deliberately separate from the flight loop. The drone's own camera stays at
160x120 with no post-processing, because that is what it actually has to fly
with; nothing here ever feeds perception. This module exists to make the
project *look* as good as it already works, and it costs seconds per frame,
which is fine for something rendered once.

PyBullet's renderer is CPU software rasterisation with no anti-aliasing, no
ambient occlusion and no post-processing, so the GPU can't help. What it does
give us is a depth buffer, and that's enough for the two effects that most
separate a cinematic image from a debug view: aerial perspective and depth of
field. The rest is supersampling and a grade.
"""
import numpy as np
import pybullet as p

import config as C

# Sky, bottom (near horizon) to top, in BGR to match OpenCV.
SKY_HORIZON = np.array([236, 224, 206], np.float32)
SKY_ZENITH = np.array([186, 148, 112], np.float32)


def _sky(h, w):
    t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    return (SKY_ZENITH * (1 - t) + SKY_HORIZON * t) * np.ones((1, w, 1), np.float32)


FAR_PLANE = 240.0


def render(client, eye, target, w, h, fov=55.0, up=(0, 0, 1),
           supersample=2, near=0.1, far=FAR_PLANE):
    """Render a view and return (bgr, depth_metres), both at w x h.

    Renders at `supersample` times the requested size and box-filters down,
    which is the only anti-aliasing available here. 2x is a good trade: most
    of the quality of 3x at half the time.
    """
    ss = max(1, int(supersample))
    W, H = w * ss, h * ss
    view = p.computeViewMatrix(list(eye), list(target), list(up))
    proj = p.computeProjectionMatrixFOV(fov, W / H, near, far)
    _, _, rgba, zbuf, _ = p.getCameraImage(
        W, H, viewMatrix=view, projectionMatrix=proj,
        renderer=p.ER_TINY_RENDERER, flags=p.ER_NO_SEGMENTATION_MASK,
        lightDirection=C.CAM_LIGHT_DIR, lightAmbientCoeff=C.CAM_LIGHT_AMBIENT,
        lightDiffuseCoeff=C.CAM_LIGHT_DIFFUSE,
        lightSpecularCoeff=C.CAM_LIGHT_SPECULAR, physicsClientId=client)

    import cv2
    rgb = np.reshape(np.array(rgba, np.uint8), (H, W, 4))[:, :, :3]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    z = np.reshape(np.array(zbuf, np.float32), (H, W))
    depth = far * near / (far - (far - near) * z)
    if ss > 1:
        bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_AREA)
    return bgr, depth


def grade(bgr, depth, focus=None, fog_start=26.0, fog_span=85.0,
          fog_max=0.40, dof=0.6, sky_at=None, exposure=1.22):
    """Sky, aerial perspective, depth of field, contrast, vignette.

    `focus` defaults to the median distance of whatever the camera actually
    hit, so the subject stays sharp as the drone moves through the city
    instead of drifting out of a fixed focal plane.
    """
    import cv2
    f = bgr.astype(np.float32)
    h, w = depth.shape
    sky_at = far_default(depth) if sky_at is None else sky_at
    sky_mask = (depth > sky_at)[:, :, None].astype(np.float32)
    sky = _sky(h, w)

    # Sky replaces the renderer's flat white void.
    f = f * (1 - sky_mask) + sky * sky_mask

    # Aerial perspective: distance fades toward the sky it sits against, which
    # is what actually reads as scale in a wide shot.
    fog = np.clip((depth - fog_start) / fog_span, 0.0, fog_max)[:, :, None]
    f = f * (1 - fog) + sky * fog

    # Depth of field. Cheap two-tap approximation: one blurred copy, mixed by
    # circle-of-confusion. Enough to separate subject from background.
    if dof > 0:
        hit = depth[depth < sky_at]
        focal = float(np.median(hit)) if (focus is None and hit.size) else (focus or 18.0)
        blur = cv2.GaussianBlur(f, (0, 0), 2.6)
        coc = np.clip(np.abs(depth - focal) / 45.0, 0, 1)[:, :, None] * dof
        f = f * (1 - coc) + blur * coc

    # Grade. An earlier version used a stronger S-curve and a deeper vignette
    # and came out muddy next to the untouched onboard panel beside it -- the
    # curve pulls midtones down, and this renderer starts dark. Lift exposure
    # first, then apply a light curve.
    n = np.clip(f / 255.0, 0, 1)
    n = np.clip(n * exposure - 0.010, 0, 1)
    n = n * n * (3 - 2 * n) * 0.18 + n * 0.82
    n[:, :, 2] *= 1.03
    n[:, :, 0] *= 0.985

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    n *= np.clip(1.03 - 0.13 * r ** 2.2, 0, 1)[:, :, None]
    return np.clip(n * 255.0, 0, 255).astype(np.uint8)


def far_default(depth):
    """Distance beyond which a pixel is sky rather than geometry.

    Fixed against the far plane, not a percentile of the frame. An earlier
    percentile version misfired whenever a shot was mostly close geometry: the
    99.5th percentile landed on a distant rooftop instead of the sky, so a
    building edge got painted with the sky gradient and showed up as a pale
    wedge hanging in mid-air.
    """
    return FAR_PLANE * 0.85


def chase_camera(pos, yaw, prev=None, back=13.0, up=10.5, smooth=0.90,
                 look_ahead=5.0):
    """A camera that trails the drone instead of snapping to it.

    Exponential smoothing on both eye and target, so the shot glides and lags
    slightly through turns the way a real chase shot does. Returns
    (eye, target, state) -- pass `state` back in as `prev`.
    """
    pos = np.asarray(pos, dtype=np.float64)
    want_eye = pos + np.array([-back * np.cos(yaw), -back * np.sin(yaw), up])
    # A high documentary angle: far enough back and up to hold the drone,
    # the buildings around it and the boundary wall in one shot. The world is
    # a walled compound, so a low chase angle sees almost nothing but tarmac.
    want_tgt = pos + np.array([look_ahead * np.cos(yaw),
                               look_ahead * np.sin(yaw), 0.8])
    if prev is None:
        eye, tgt = want_eye, want_tgt
    else:
        a = smooth
        eye = a * prev[0] + (1 - a) * want_eye
        tgt = a * prev[1] + (1 - a) * want_tgt
    # Never dip below the rooftops of the ground plane.
    eye[2] = max(eye[2], 1.2)
    return eye, tgt, (eye, tgt)
