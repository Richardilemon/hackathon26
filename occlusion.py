"""
occlusion.py - is a wall point visible from an oblique camera, or hidden behind trees/buildings?

A surface model (highest lidar point per 0.5 m cell, trees included) is built from the AHN6
COPC tile. Rays from wall sample points towards the camera are marched over it.
"""
import numpy as np
import laspy


class SurfaceModel:
    def __init__(self, copc_urls, bbox, cell=0.5, drop_classes=(7, 18), keep_classes=None):
        """keep_classes: only these lidar classes block the view, e.g. (2, 6, 9, 26) = ground,
        buildings, water, structures. Use it for the visibility test when the photos are
        leaf-off (19 March 2026): bare trees in the lidar scan should not hide a wall."""
        self.x0, self.y0, x1, y1 = bbox
        self.cell = cell
        self.W = int(np.ceil((x1 - self.x0) / cell))
        self.H = int(np.ceil((y1 - self.y0) / cell))
        if isinstance(copc_urls, str):
            copc_urls = [copc_urls]
        xs, ys, zs = [], [], []
        for url in copc_urls:          # all lidar tiles that touch the bbox
            with laspy.CopcReader.open(url) as r:
                pts = r.query(bounds=laspy.copc.Bounds(mins=[self.x0, self.y0], maxs=[x1, y1]))
            cls = np.asarray(pts.classification)
            keep = np.isin(cls, keep_classes) if keep_classes is not None else ~np.isin(cls, drop_classes)
            xs.append(np.asarray(pts.x)[keep]); ys.append(np.asarray(pts.y)[keep]); zs.append(np.asarray(pts.z)[keep])
        x, y, z = np.concatenate(xs), np.concatenate(ys), np.concatenate(zs)
        c = ((x - self.x0) / cell).astype(int)
        r_ = ((y - self.y0) / cell).astype(int)
        ok = (c >= 0) & (c < self.W) & (r_ >= 0) & (r_ < self.H)
        dsm = np.full(self.H * self.W, -100.0)
        np.maximum.at(dsm, r_[ok] * self.W + c[ok], z[ok])
        dsm = dsm.reshape(self.H, self.W)
        # Fill empty cells with the LOWEST filled neighbour, a few passes. (Max would be wrong: with only
        # buildings and ground kept, a cell in front of a wall whose points were all cars or hedges is
        # empty, and filling it from the roof next door builds a fake wall that hides the facade.)
        for _ in range(4):
            empty = dsm < -50
            if not empty.any():
                break
            pad = np.pad(np.where(dsm < -50, np.inf, dsm), 1, constant_values=np.inf)
            nb = np.min([pad[1 + dy:self.H + 1 + dy, 1 + dx:self.W + 1 + dx]
                         for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=0)
            fill = empty & np.isfinite(nb)
            dsm[fill] = nb[fill]
        if (dsm < -50).any():                   # still empty (large gaps): use the lowest ground height
            dsm[dsm < -50] = float(np.percentile(dsm[dsm > -50], 1)) if (dsm > -50).any() else 0.0
        self.dsm = dsm
        self.n_points = int(ok.sum())
        self.zmax = float(dsm.max())

    def height(self, x, y):
        c = np.clip(((x - self.x0) / self.cell).astype(int), 0, self.W - 1)
        r = np.clip(((y - self.y0) / self.cell).astype(int), 0, self.H - 1)
        return self.dsm[r, c]

    def visible(self, P, cam_xyz, normal, start=0.7, step=0.5, tol=0.4):
        """P: (N,3) wall points. Returns a bool array: True where the ray to the camera is clear."""
        C = np.asarray(cam_xyz, float)
        P = np.asarray(P, float) + np.asarray(normal, float) * start
        d = C - P
        horiz = np.hypot(d[:, 0], d[:, 1])
        d /= horiz[:, None]                      # per metre of horizontal travel
        # march until the ray is above everything in the surface model
        need = np.clip((self.zmax + 1 - P[:, 2]) / np.maximum(d[:, 2], 1e-3), 0, 400)
        n_steps = int(np.ceil(need.max() / step)) + 1
        t = np.arange(n_steps) * step
        X = P[:, 0, None] + d[:, 0, None] * t
        Y = P[:, 1, None] + d[:, 1, None] * t
        Z = P[:, 2, None] + d[:, 2, None] * t
        blocked = (self.height(X, Y) > Z + tol) & (t[None, :] <= need[:, None])
        return ~blocked.any(axis=1)


def wall_samples(frame, spacing=1.0, margin=0.3):
    """Grid of points on the wall (inside its outline), with their (s, z) wall coordinates."""
    from matplotlib.path import Path
    s0, s1 = frame["s"].min() + margin, frame["s"].max() - margin
    z0, z1 = frame["z"].min() + margin, frame["z"].max() - margin
    if s1 <= s0 or z1 <= z0:
        return np.zeros((0, 3)), np.zeros((0, 2))
    ns = max(2, int((s1 - s0) / spacing) + 1)
    nz = max(2, int((z1 - z0) / spacing) + 1)
    S, Z = np.meshgrid(np.linspace(s0, s1, ns), np.linspace(z0, z1, nz))
    S, Z = S.ravel(), Z.ravel()
    inside = Path(np.stack([frame["s"], frame["z"]], 1)).contains_points(np.stack([S, Z], 1))
    S, Z = S[inside], Z[inside]
    X = frame["o"][0] + S * frame["u"][0]
    Y = frame["o"][1] + S * frame["u"][1]
    return np.stack([X, Y, Z], 1), np.stack([S, Z], 1)
