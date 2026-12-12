"""
oblique_camera.py - camera model for the 2026 Leica CityMapper-2 oblique photos
(Beeldmateriaal Nederland, Leeuwarden hackathon data).

World -> photo, following the Beeldmateriaal convention (spec Bijlage A, eq. A.1-A.14):
    (X - X0, Y - Y0, Z - Z0)^T = lambda * R_omega * R_phi * R_kappa * (x, y, -c)^T
with RD New + NAP world coordinates, angles in degrees, photo coordinates in mm.

Calibration (Leica certificate, serial 96761): the delivered images are distortion-free,
with the nominal focal length (112 mm for the four oblique heads), pixel size 0.00376 mm,
14192 x 10640 pixels and the principal point in the image centre.

Usage:
    cams = load_cameras("obliek_hackathon2026.gpkg")
    cam = cams["2026_03_19_02_A_12048120336_B_hrl"]
    col, row, in_front = cam.project(X, Y, Z)        # numpy arrays
"""

import math
from dataclasses import dataclass

import numpy as np

FOCAL_MM = 112.0          # oblique heads (F, B, L, R); nadir would be 71.0
PIXEL_MM = 0.00376
COLS, ROWS = 14192, 10640


def rotation(omega, phi, kappa):
    """R = R_omega R_phi R_kappa (camera -> terrain), angles in degrees (eq. A.2-A.14)."""
    w, p, k = map(math.radians, (omega, phi, kappa))
    rw = np.array([[1, 0, 0], [0, math.cos(w), -math.sin(w)], [0, math.sin(w), math.cos(w)]])
    rp = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    rk = np.array([[math.cos(k), -math.sin(k), 0], [math.sin(k), math.cos(k), 0], [0, 0, 1]])
    return rw @ rp @ rk


@dataclass
class ObliqueCamera:
    name: str
    X0: float
    Y0: float
    Z0: float
    omega: float
    phi: float
    kappa: float
    url: str = ""
    focal_mm: float = FOCAL_MM
    # photo axes -> pixels. Camera x runs along the short side (rows), camera y along the
    # long side (columns). The image files are stored "far side up": B, L and R photos use
    # (-1, -1); F photos are stored turned 180 degrees and need (+1, +1). __post_init__ picks
    # the right one per photo. Verified 11 Dec 2026 by drawing 3DBAG LoD2.2 roofs on real B, L,
    # R and F photos: roof edges and rooftop units land within a few pixels (~10-30 cm).
    x_to_row: float = -1.0
    y_to_col: float = -1.0
    auto_orient: bool = True

    def __post_init__(self):
        self.R = rotation(self.omega, self.phi, self.kappa)
        if self.auto_orient:
            # flip 180 degrees if the far side of the view would land at the bottom of the image
            gx, gy = self.ground_point(0.0)
            d = self.direction[:2] / np.linalg.norm(self.direction[:2])
            _, r_far, _ = self.project(gx + 150 * d[0], gy + 150 * d[1], 0.0)
            _, r_near, _ = self.project(gx - 150 * d[0], gy - 150 * d[1], 0.0)
            if r_far > r_near:
                self.x_to_row, self.y_to_col = -self.x_to_row, -self.y_to_col

    @property
    def direction(self):
        """Unit vector along the optical axis (where the camera looks), in RD/NAP."""
        return self.R @ np.array([0.0, 0.0, -1.0])

    def photo_mm(self, X, Y, Z):
        """World points -> photo coordinates (x, y) in mm, plus a mask of points in front."""
        d = np.stack([np.asarray(X, float) - self.X0, np.asarray(Y, float) - self.Y0,
                      np.asarray(Z, float) - self.Z0], axis=0)
        v = self.R.T @ d.reshape(3, -1)          # camera frame
        with np.errstate(divide="ignore", invalid="ignore"):
            x = -self.focal_mm * v[0] / v[2]
            y = -self.focal_mm * v[1] / v[2]
        shape = np.shape(X)
        return x.reshape(shape), y.reshape(shape), (v[2] < 0).reshape(shape)

    def project(self, X, Y, Z):
        """World points -> pixel (col, row), plus a mask of points in front of the camera."""
        x, y, front = self.photo_mm(X, Y, Z)
        col = COLS / 2 + self.y_to_col * y / PIXEL_MM
        row = ROWS / 2 + self.x_to_row * x / PIXEL_MM
        return col, row, front

    def in_image(self, col, row, margin=0):
        return (col >= margin) & (col < COLS - margin) & (row >= margin) & (row < ROWS - margin)

    def ground_point(self, z=0.0):
        """Where the optical axis hits a horizontal plane at height z (NAP)."""
        d = self.direction
        t = (z - self.Z0) / d[2]
        return self.X0 + t * d[0], self.Y0 + t * d[1]

    def view_angle_to_wall(self, wall_normal_xy, wall_point):
        """Angle (deg) between the wall's outward normal and the direction to the camera:
        0 = straight-on view, > 90 = the camera sees the back of the wall."""
        to_cam = np.array([self.X0 - wall_point[0], self.Y0 - wall_point[1], self.Z0 - wall_point[2]])
        n = np.array([wall_normal_xy[0], wall_normal_xy[1], 0.0])
        cosang = (to_cam @ n) / (np.linalg.norm(to_cam) * np.linalg.norm(n))
        return math.degrees(math.acos(max(-1.0, min(1.0, cosang))))


def load_cameras(gpkg_path):
    import geopandas as gpd
    g = gpd.read_file(gpkg_path)
    cams = {}
    for r in g.itertuples():
        cams[r.BESTANDSNAAM] = ObliqueCamera(r.BESTANDSNAAM, r.X, r.Y, r.Z, r.OMEGA, r.PHI, r.KAPPA,
                                             getattr(r, "PRESIGNED_URL", ""))
    return cams
