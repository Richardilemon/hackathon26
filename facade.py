"""
facade.py - cut out and straighten a 3DBAG wall from an oblique photo.

straighten(cam, image_path, wall_coords, res=0.03) returns an RGB image of the wall seen
head-on, at `res` metres per pixel (so window sizes can be measured in metres), plus a
mask of the wall polygon. Wall pixel (i, j) = (res * i metres along the wall from its left
edge, res * j metres down from its top edge), as seen from outside.
"""
import math

import numpy as np
import cv2
import rasterio
from rasterio.windows import Window


def newell_normal(ring):
    n = np.zeros(3)
    for a, b in zip(ring, np.roll(ring, -1, axis=0)):
        n += [(a[1] - b[1]) * (a[2] + b[2]), (a[2] - b[2]) * (a[0] + b[0]), (a[0] - b[0]) * (a[1] + b[1])]
    norm = np.linalg.norm(n)
    return n / norm if norm else n


def wall_frame(ring, outward_hint=None):
    """Horizontal outward normal, along-wall unit vector u (to the right seen from outside),
    the wall's (s, z) outline and its extent."""
    n = newell_normal(ring)
    n[2] = 0.0
    if np.linalg.norm(n) < 1e-6:
        return None
    n /= np.linalg.norm(n)
    if outward_hint is not None and np.dot(n[:2], outward_hint[:2]) < 0:
        n = -n
    u = np.array([-n[1], n[0], 0.0])
    o = ring[0]
    s = (ring[:, :2] - o[:2]) @ u[:2]
    z = ring[:, 2]
    return dict(n=n, u=u, o=o, s=s, z=z, width=float(s.max() - s.min()), height=float(z.max() - z.min()))


def view_angle(cam, frame):
    c = np.array([frame["o"][0], frame["o"][1], frame["z"].mean()])
    c[:2] += frame["u"][:2] * (frame["s"].min() + frame["s"].max()) / 2
    to_cam = np.array([cam.X0, cam.Y0, cam.Z0]) - c
    cosang = np.dot(to_cam, frame["n"]) / np.linalg.norm(to_cam)
    return math.degrees(math.acos(max(-1.0, min(1.0, cosang)))), c


def read_window(ds, c_lo, r_lo, w, h):
    """Read an RGB window, padding with black outside the image. rasterio's boundless=True
    silently returns all zeros on some of these JPEG/YCbCr TIFFs, so pad by hand."""
    out = np.zeros((3, h, w), np.uint8)
    c0, r0 = max(0, c_lo), max(0, r_lo)
    c1, r1 = min(ds.width, c_lo + w), min(ds.height, r_lo + h)
    if c1 > c0 and r1 > r0:
        out[:, r0 - r_lo:r1 - r_lo, c0 - c_lo:c1 - c_lo] = ds.read([1, 2, 3], window=Window(c0, r0, c1 - c0, r1 - r0))
    return out


def straighten(cam, image_path, frame, res=0.03, max_px=4000):
    s0, s1 = frame["s"].min(), frame["s"].max()
    z0, z1 = frame["z"].min(), frame["z"].max()
    W = max(1, min(max_px, int(round((s1 - s0) / res))))
    H = max(1, min(max_px, int(round((z1 - z0) / res))))
    ii, jj = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    S = s0 + ii * (s1 - s0) / W
    Z = z1 - jj * (z1 - z0) / H
    X = frame["o"][0] + S * frame["u"][0]
    Y = frame["o"][1] + S * frame["u"][1]
    col, row, front = cam.project(X, Y, Z)
    if not front.all():
        return None, None
    c_lo, c_hi = int(np.floor(col.min())) - 2, int(np.ceil(col.max())) + 2
    r_lo, r_hi = int(np.floor(row.min())) - 2, int(np.ceil(row.max())) + 2
    with rasterio.open(image_path) as ds:
        if c_hi < 0 or r_hi < 0 or c_lo >= ds.width or r_lo >= ds.height:
            return None, None
        src = read_window(ds, c_lo, r_lo, c_hi - c_lo, r_hi - r_lo)
    src = np.ascontiguousarray(np.transpose(src, (1, 2, 0)))
    out = cv2.remap(src, (col - c_lo).astype(np.float32), (row - r_lo).astype(np.float32),
                    interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    poly = np.stack([(frame["s"] - s0) / (s1 - s0) * W, (z1 - frame["z"]) / (z1 - z0) * H], 1)
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [poly.astype(np.int32)], 255)
    return out, mask
