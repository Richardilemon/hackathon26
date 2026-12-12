#!/usr/bin/env python3
"""
roof_passport.py - enrich 3DBAG buildings with roof information from
AHN6 point clouds (COPC) and 2026 CIR orthophotos.

For every building footprint it computes:
  * roof planes from the lidar (RANSAC): slope, facing direction, flat vs sloped area
  * rooftop obstacles: lidar points sticking out above the roof planes
    (chimneys, vents, AC units, dormers, panel racks, overhanging trees)
  * existing roof greenery from NDVI on the CIR orthophoto
  * usable flat roof area for a green roof (flat, no obstacles, not already green)
    and how much rain that roof could hold
  * solar-suitable sloped area (facing E-S-W, no obstacles)

Output: a GeoPackage with two layers
  roof_passport   - the input footprints with new rp_* attributes
  roof_obstacles  - one point per detected obstacle (for checking in QGIS)

Example (Leeuwarden hackathon data):
  python roof_passport.py \
      --buildings 3dbag_tile.gpkg --layer pand \
      --pc-index ahn6_copc_laz_leeuwarden.geojson \
      --cir-index ortho_cir_2026_leeuwarden.geojson \
      --bbox 183000 579000 183500 579500 \
      --out roof_passport.gpkg

Instead of the index files you can pass downloaded files with --pc and --cir.
Run with --help for all options.

Requirements: pip install "laspy[lazrs]" requests rasterio geopandas shapely scipy numpy
"""

import argparse
import math
import os
import sys
import time

import geopandas as gpd
import laspy
import numpy as np
import rasterio
import requests
import shapely
from rasterio.enums import Resampling
from rasterio.features import geometry_mask, rasterize
from rasterio.transform import from_origin
from rasterio.windows import from_bounds as window_from_bounds
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry import Point

RD = 28992

# faster and more robust remote reads of the orthophoto tiles over HTTP
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "4")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "2")
os.environ.setdefault("VSI_CACHE", "TRUE")


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def is_url(s):
    return isinstance(s, str) and s.lower().startswith(("http://", "https://"))


_resolved = {}


def resolve_url(href):
    """Follow redirects once (basisdata.nl -> object storage) so that every
    range request afterwards goes straight to the final host."""
    if not is_url(href):
        return href
    if href not in _resolved:
        try:
            r = requests.head(href, allow_redirects=True, timeout=30)
            _resolved[href] = r.url if r.ok else href
        except requests.RequestException:
            _resolved[href] = href
    return _resolved[href]


def to_rd(gdf):
    """Make sure a GeoDataFrame is in RD New (EPSG:28992). 3DBAG files can be
    EPSG:7415 (RD New + NAP), whose horizontal part is already RD New."""
    if gdf.crs is None:
        return gdf.set_crs(RD)
    epsg = gdf.crs.to_epsg()
    if epsg == RD:
        return gdf
    if epsg == 7415 or any(s.to_epsg() == RD for s in getattr(gdf.crs, "sub_crs_list", [])):
        return gdf.set_crs(RD, allow_override=True)
    return gdf.to_crs(RD)


def align_bounds(b, cell):
    """Expand bounds outward to multiples of `cell`."""
    xmin, ymin, xmax, ymax = b
    return (math.floor(xmin / cell) * cell, math.floor(ymin / cell) * cell,
            math.ceil(xmax / cell) * cell, math.ceil(ymax / cell) * cell)


def intersect_bounds(a, b):
    xmin, ymin = max(a[0], b[0]), max(a[1], b[1])
    xmax, ymax = min(a[2], b[2]), min(a[3], b[3])
    if xmin >= xmax or ymin >= ymax:
        return None
    return (xmin, ymin, xmax, ymax)


# --------------------------------------------------------------------------
# Tile sources: an index GeoJSON (outline + download link per tile) or files
# --------------------------------------------------------------------------

class TileSource:
    def __init__(self, tiles):
        # tiles: list of (bounds tuple, href)
        self.tiles = tiles

    @classmethod
    def from_index(cls, path, exts):
        gdf = to_rd(gpd.read_file(path))
        # pick the column that looks most like a download link
        col, best = None, 0
        for c in gdf.columns:
            if c == "geometry":
                continue
            vals = gdf[c].dropna()
            if vals.empty or not isinstance(vals.iloc[0], str):
                continue
            v = vals.iloc[0].lower()
            has_ext = any(e in v for e in exts)
            score = (4 if is_url(v) else 0) + (2 if ("/" in v or "\\" in v) else 0) + (1 if has_ext else 0)
            if score > best and (has_ext or is_url(v)):
                col, best = c, score
        if col is None:
            sys.exit(f"Could not find a download-link column in {path}. Columns: {list(gdf.columns)}")
        base = os.path.dirname(os.path.abspath(path))
        tiles = []
        for geom, href in zip(gdf.geometry, gdf[col]):
            if not isinstance(href, str):
                continue
            if not is_url(href) and not os.path.isabs(href):
                href = os.path.join(base, href)
            tiles.append((tuple(geom.bounds), href))
        log(f"{path}: {len(tiles)} tiles, links taken from column '{col}'")
        return cls(tiles)

    @classmethod
    def from_raster_files(cls, paths):
        tiles = []
        for p in paths:
            with rasterio.open(gdal_path(p)) as ds:
                tiles.append((tuple(ds.bounds), p))
        return cls(tiles)

    @classmethod
    def from_pointcloud_files(cls, paths):
        tiles = []
        for p in paths:
            src = resolve_url(p)
            if is_copc(src):
                with laspy.CopcReader.open(src) as r:
                    h = r.header
            else:
                with laspy.open(src) as r:
                    h = r.header
            tiles.append(((h.mins[0], h.mins[1], h.maxs[0], h.maxs[1]), p))
        return cls(tiles)

    def intersecting(self, bounds):
        return [(b, h) for b, h in self.tiles if intersect_bounds(b, bounds)]

    def total_bounds(self):
        arr = np.array([b for b, _ in self.tiles])
        return (arr[:, 0].min(), arr[:, 1].min(), arr[:, 2].max(), arr[:, 3].max())


def gdal_path(href):
    href = resolve_url(href)
    return f"/vsicurl/{href}" if is_url(href) else href


def is_copc(src):
    if str(src).lower().split("?")[0].endswith(".copc.laz"):
        return True
    try:
        with laspy.CopcReader.open(src):
            return True
    except Exception:
        return False


# --------------------------------------------------------------------------
# Readers
# --------------------------------------------------------------------------

class CirReader:
    """Reads NIR and red from CIR orthophoto tiles, resampled (average) to `cell`."""

    def __init__(self, source, nir_band, red_band, cell):
        self.source = source
        self.bands = [nir_band, red_band]
        self.cell = cell
        self._open = {}

    def _ds(self, href):
        if href not in self._open:
            self._open[href] = rasterio.open(gdal_path(href))
        return self._open[href]

    def read(self, bounds):
        c = self.cell
        xmin, ymin, xmax, ymax = bounds
        H, W = round((ymax - ymin) / c), round((xmax - xmin) / c)
        out = np.full((2, H, W), np.nan, dtype=np.float32)
        for _, href in self.source.intersecting(bounds):
            ds = self._ds(href)
            ib = intersect_bounds(bounds, tuple(ds.bounds))
            if ib is None:
                continue
            ib = align_bounds(ib, c)
            ib = intersect_bounds(ib, bounds)
            h, w = round((ib[3] - ib[1]) / c), round((ib[2] - ib[0]) / c)
            if h == 0 or w == 0:
                continue
            win = window_from_bounds(*ib, transform=ds.transform)
            data = ds.read(self.bands, window=win, out_shape=(2, h, w),
                           resampling=Resampling.average, boundless=False).astype(np.float32)
            r0, c0 = round((ymax - ib[3]) / c), round((ib[0] - xmin) / c)
            out[:, r0:r0 + h, c0:c0 + w] = data
        return out

    def close(self):
        for ds in self._open.values():
            ds.close()


class PointReader:
    """Reads lidar points for a bounding box from COPC (local or http) or plain LAS/LAZ."""

    def __init__(self, source, drop_classes):
        self.source = source
        self.drop = np.array(sorted(drop_classes), dtype=np.uint8)
        self._copc = {}
        self._las = {}

    def _read_tile(self, href, bounds):
        src = resolve_url(href)
        if src not in self._copc and src not in self._las:
            if is_copc(src):
                self._copc[src] = laspy.CopcReader.open(src)
            else:
                self._las[src] = laspy.read(src)
        if src in self._copc:
            rec = self._copc[src].query(bounds=laspy.copc.Bounds(
                mins=np.array(bounds[:2], dtype=float), maxs=np.array(bounds[2:], dtype=float)))
        else:
            las = self._las[src]
            m = ((las.x >= bounds[0]) & (las.x < bounds[2]) &
                 (las.y >= bounds[1]) & (las.y < bounds[3]))
            rec = las.points[m]
        x, y = np.asarray(rec.x), np.asarray(rec.y)
        keep = (x >= bounds[0]) & (x < bounds[2]) & (y >= bounds[1]) & (y < bounds[3])
        return dict(
            x=x[keep], y=y[keep], z=np.asarray(rec.z)[keep],
            cls=np.asarray(rec.classification, dtype=np.uint8)[keep],
            ret=np.asarray(rec.return_number, dtype=np.uint8)[keep],
            nret=np.asarray(rec.number_of_returns, dtype=np.uint8)[keep],
        )

    def read(self, bounds):
        parts = [self._read_tile(h, bounds) for _, h in self.source.intersecting(bounds)]
        if not parts:
            return None
        pts = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        keep = ~np.isin(pts["cls"], self.drop)
        return {k: v[keep] for k, v in pts.items()}

    def close(self):
        for r in self._copc.values():
            # laspy 2.7's CopcReader has no close(); it is a context manager instead
            if hasattr(r, "close"):
                r.close()
            elif hasattr(r, "__exit__"):
                r.__exit__(None, None, None)


# --------------------------------------------------------------------------
# Roof analysis
# --------------------------------------------------------------------------

def largest_component(xy, cell):
    """Boolean mask of the points in the largest 8-connected blob (on a `cell` grid)."""
    ij = np.floor((xy - xy.min(0)) / cell).astype(int)
    shape = tuple(ij.max(0) + 1)
    grid = np.zeros(shape, dtype=bool)
    grid[ij[:, 0], ij[:, 1]] = True
    comp, n = ndimage.label(grid, structure=np.ones((3, 3), dtype=bool))
    if n <= 1:
        return np.ones(len(xy), dtype=bool)
    pc = comp[ij[:, 0], ij[:, 1]]
    return pc == np.argmax(np.bincount(pc)[1:]) + 1


def ransac_planes(P, rng, thr, min_inliers, max_planes, cell=0.5, iters=300, batch=50, max_score_pts=15000):
    """Sequential RANSAC with a connectivity check (a plane must be one blob).
    Returns list of (normal, d) with normal pointing up, and a label per point
    (-1 = no plane, -2 = wall-like plane)."""
    n = len(P)
    labels = np.full(n, -1, dtype=np.int32)
    remaining = np.arange(n)
    planes = []
    cos_wall = math.cos(math.radians(75))
    while len(remaining) >= min_inliers and len(planes) < max_planes:
        Q = P[remaining]
        S = Q if len(Q) <= max_score_pts else Q[rng.choice(len(Q), max_score_pts, replace=False)]
        best, best_count = None, 0
        for _ in range(max(1, iters // batch)):
            tri = rng.integers(0, len(Q), size=(batch, 3))
            p0, p1, p2 = Q[tri[:, 0]], Q[tri[:, 1]], Q[tri[:, 2]]
            nv = np.cross(p1 - p0, p2 - p0)
            norm = np.linalg.norm(nv, axis=1)
            ok = norm > 1e-6
            if not ok.any():
                continue
            nv = nv[ok] / norm[ok, None]
            d = -(nv * p0[ok]).sum(1)
            counts = (np.abs(S @ nv.T + d) < thr).sum(0)
            j = int(np.argmax(counts))
            if counts[j] > best_count:
                best_count, best = counts[j], (nv[j], d[j])
        if best is None:
            break
        nv, d = best
        inl = np.abs(Q @ nv + d) < thr
        if inl.sum() < 3:
            break
        # least-squares refinement
        c = Q[inl].mean(0)
        _, _, vt = np.linalg.svd(Q[inl] - c, full_matrices=False)
        nv = vt[-1]
        if nv[2] < 0:
            nv = -nv
        d = -nv @ c
        inl = np.abs(Q @ nv + d) < thr
        if inl.sum() < min_inliers:
            break
        if abs(nv[2]) < cos_wall:  # (near) vertical: wall points, not a roof
            labels[remaining[inl]] = -2
            remaining = remaining[~inl]
            continue
        # keep only the largest connected blob of inliers; the rest goes back in the pool
        idx_in = np.where(inl)[0]
        blob = largest_component(Q[idx_in, :2], cell)
        if blob.sum() < min_inliers:
            remaining = remaining[~inl]  # scattered coplanar points: not a plane
            continue
        take = np.zeros(len(Q), dtype=bool)
        take[idx_in[blob]] = True
        labels[remaining[take]] = len(planes)
        planes.append((nv, d))
        remaining = remaining[~take]
    return planes, labels


def plane_slope_azimuth(nv):
    slope = math.degrees(math.acos(min(1.0, abs(nv[2]))))
    # direction the roof faces (downslope), degrees clockwise from north
    az = (math.degrees(math.atan2(nv[0], nv[1])) + 360) % 360
    return slope, az


def analyze_building(px, py, pz, pnret, geom, ndvi_chunk, chunk_origin, a, rng):
    """Return (attributes dict, list of obstacle dicts)."""
    cell = a.cell
    res = dict(rp_status="ok", rp_n_pts=int(len(px)))
    obstacles = []
    fp_area = geom.area
    res["rp_pts_per_m2"] = round(len(px) / fp_area, 1) if fp_area > 0 else 0.0
    if len(px) < a.min_points:
        res["rp_status"] = "too_few_points" if len(px) else "no_points"
        return res, obstacles

    P = np.column_stack([px, py, pz])
    origin = P.min(0)
    Pc = P - origin  # local coordinates for numerical stability
    planes, labels = ransac_planes(Pc, rng, a.plane_thr, a.min_plane_pts, a.max_planes, cell=a.cell)
    if not planes:
        res["rp_status"] = "no_planes"
        return res, obstacles

    # building grid, aligned with the chunk grid
    gx0, gy0, gx1, gy1 = align_bounds(geom.bounds, cell)
    H, W = round((gy1 - gy0) / cell), round((gx1 - gx0) / cell)
    transform = from_origin(gx0, gy1, cell, cell)
    fp = geometry_mask([geom], out_shape=(H, W), transform=transform, invert=True)

    col = np.clip(((px - gx0) / cell).astype(int), 0, W - 1)
    row = np.clip(((gy1 - py) / cell).astype(int), 0, H - 1)
    flat_idx = row * W + col

    # plane areas -> drop tiny planes (they become obstacle candidates)
    K = len(planes)
    on_plane = labels >= 0
    counts = np.bincount(flat_idx[on_plane] * K + labels[on_plane], minlength=H * W * K).reshape(H * W, K)
    plane_cells = (counts > 0).sum(0)
    small = np.where(plane_cells * cell * cell < a.min_plane_area)[0]
    if len(small):
        labels[np.isin(labels, small)] = -1
        counts[:, small] = 0
    big = [k for k in range(K) if k not in set(small)]
    if not big:
        res["rp_status"] = "no_planes"
        return res, obstacles

    lab = np.where(counts.sum(1) > 0, counts.argmax(1), -1).reshape(H, W)

    # small planes sitting ON TOP of a bigger roof plane (HVAC boxes, plant rooms,
    # dormer tops, lift housings) are obstacles, not roof
    def plane_z(k, rr, cc):
        nv, d = planes[k]
        xl = gx0 + (cc + 0.5) * cell - origin[0]
        yl = gy1 - (rr + 0.5) * cell - origin[1]
        return -(nv[0] * xl + nv[1] * yl + d) / nv[2]

    for k in sorted(big, key=lambda k: plane_cells[k]):
        mk = lab == k
        if not mk.any() or mk.sum() * cell * cell >= a.max_obstacle_plane_area:
            continue
        ring = ndimage.binary_dilation(mk, iterations=2) & ~mk & fp
        rl = lab[ring]
        rl = rl[(rl >= 0) & (rl != k)]
        if len(rl) < 0.5 * max(ring.sum(), 1):
            continue
        j = int(np.bincount(rl).argmax())
        rr, cc = np.nonzero(mk)
        if np.mean(plane_z(k, rr, cc) - plane_z(j, rr, cc)) > a.obstacle_min_h:
            labels[labels == k] = -1
            counts[:, k] = 0
            big.remove(k)
            lab = np.where(counts.sum(1) > 0, counts.argmax(1), -1).reshape(H, W)
    if not big:
        res["rp_status"] = "no_planes"
        return res, obstacles

    # fill small lidar gaps (dark/wet roofs) from the nearest labelled cell
    empty = lab < 0
    if empty.any() and (~empty).any():
        dist, (ri, ci) = ndimage.distance_transform_edt(empty, return_indices=True)
        fill = empty & fp & (dist <= a.gap_fill_cells)
        lab[fill] = lab[ri[fill], ci[fill]]
    lab[~fp] = -1

    slopes = np.full(K, np.nan)
    azims = np.full(K, np.nan)
    for k in big:
        slopes[k], azims[k] = plane_slope_azimuth(planes[k][0])

    # obstacles: points above the nearest roof plane
    inl = labels >= 0
    cand = np.where(labels == -1)[0]
    obst_pts = np.zeros(len(px), dtype=bool)
    resid = np.zeros(len(px))
    if len(cand) and inl.any():
        tree = cKDTree(Pc[inl, :2])
        dd, nn = tree.query(Pc[cand, :2], distance_upper_bound=a.obstacle_search_r)
        found = np.isfinite(dd)
        cand, nn = cand[found], nn[found]
        k_of = labels[np.where(inl)[0][nn]]
        nvs = np.array([planes[k][0] for k in k_of]).reshape(-1, 3)
        ds_ = np.array([planes[k][1] for k in k_of])
        zp = -(nvs[:, 0] * Pc[cand, 0] + nvs[:, 1] * Pc[cand, 1] + ds_) / nvs[:, 2]
        r = Pc[cand, 2] - zp
        resid[cand] = r
        obst_pts[cand[r > a.obstacle_min_h]] = True

    obst_cells = np.zeros(H * W, dtype=bool)
    obst_cells[flat_idx[obst_pts]] = True
    obst_cells = obst_cells.reshape(H, W) & fp

    # NDVI on the building grid
    ndvi = np.full((H, W), np.nan, dtype=np.float32)
    if ndvi_chunk is not None:
        cx0, cy1 = chunk_origin
        r0, c0 = round((cy1 - gy1) / cell), round((gx0 - cx0) / cell)
        ndvi = ndvi_chunk[r0:r0 + H, c0:c0 + W]
    green = np.nan_to_num(ndvi, nan=-1) > a.ndvi_thr

    # obstacle components
    comp, ncomp = ndimage.label(obst_cells, structure=np.ones((3, 3), dtype=bool))
    keep_mask = np.zeros_like(obst_cells)
    if ncomp:
        pt_comp = comp.ravel()[flat_idx[obst_pts]]
        npts = np.bincount(pt_comp, minlength=ncomp + 1)
        maxh = np.zeros(ncomp + 1)
        np.maximum.at(maxh, pt_comp, resid[obst_pts])
        multi = np.bincount(pt_comp, weights=(pnret[obst_pts] > 1).astype(float), minlength=ncomp + 1)
        for k in range(1, ncomp + 1):
            if npts[k] < a.obstacle_min_pts:
                continue
            cm = comp == k
            keep_mask |= cm
            rr, cc = np.nonzero(cm)
            area = cm.sum() * cell * cell
            mean_ndvi = float(np.nanmean(ndvi[cm])) if np.isfinite(ndvi[cm]).any() else float("nan")
            veg_like = (np.isfinite(mean_ndvi) and mean_ndvi > a.ndvi_thr) or multi[k] / npts[k] > 0.5
            if veg_like:
                kind = "vegetation"
            elif maxh[k] > 4:
                kind = "tall_structure"
            elif area > 6:
                kind = "large_structure"  # dormer, plant room, panel field
            else:
                kind = "small_structure"  # chimney, vent, AC unit, antenna
            obstacles.append(dict(
                x=gx0 + (cc.mean() + 0.5) * cell, y=gy1 - (rr.mean() + 0.5) * cell,
                area_m2=round(area, 2), max_h_m=round(float(maxh[k]), 2),
                n_pts=int(npts[k]), mean_ndvi=round(mean_ndvi, 3) if np.isfinite(mean_ndvi) else None,
                kind=kind))

    clear = ndimage.binary_dilation(keep_mask, iterations=a.obstacle_clearance_cells) & fp
    roof = lab >= 0
    slope_grid = np.where(roof, slopes[np.maximum(lab, 0)], np.nan)
    az_grid = np.where(roof, azims[np.maximum(lab, 0)], np.nan)
    flat = roof & (slope_grid < a.flat_max_slope)
    sloped = roof & ~flat
    usable_flat = flat & ~clear & ~green
    facing_ok = (az_grid >= 90) & (az_grid <= 270)
    solar_sloped = sloped & (slope_grid <= 60) & facing_ok & ~clear
    cos_s = np.cos(np.radians(np.nan_to_num(slope_grid)))
    c2 = cell * cell

    # main plane = largest area
    main = max(big, key=lambda k: (lab == k).sum())
    green = green & ~keep_mask  # overhanging tree crowns are not a green roof
    res.update(
        rp_n_planes=len(big),
        rp_main_slope=round(float(slopes[main]), 1),
        rp_main_azimuth=round(float(azims[main]), 0) if slopes[main] >= a.flat_max_slope else None,
        rp_roof_cover=round(float(roof.sum() / max(fp.sum(), 1)), 2),
        rp_flat_m2=round(float(flat.sum() * c2), 1),
        rp_sloped_m2=round(float((sloped / np.maximum(cos_s, 0.2)).sum() * c2), 1),  # true sloped area
        rp_n_obst=len(obstacles),
        rp_obst_m2=round(float(keep_mask.sum() * c2), 1),
        rp_obst_veg=sum(o["kind"] == "vegetation" for o in obstacles),
        rp_green_m2=round(float((roof & green).sum() * c2), 1),
        rp_ndvi_mean=round(float(np.nanmean(ndvi[roof])), 3) if np.isfinite(ndvi[roof]).any() else None,
        rp_usable_flat_m2=round(float(usable_flat.sum() * c2), 1),
        rp_solar_sloped_m2=round(float((solar_sloped / np.maximum(cos_s, 0.2)).sum() * c2), 1),
    )
    res["rp_retention_l"] = round(res["rp_usable_flat_m2"] * a.retention_l_per_m2)
    res["rp_green_roof_cand"] = bool(res["rp_usable_flat_m2"] >= a.min_green_roof_m2)
    return res, obstacles


# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--buildings", required=True, help="3DBAG GeoPackage (or any footprint file)")
    ap.add_argument("--layer", default="pand", help="layer with footprints (3DBAG: pand)")
    ap.add_argument("--id-col", default="identificatie")
    ap.add_argument("--bbox", nargs=4, type=float, metavar=("XMIN", "YMIN", "XMAX", "YMAX"),
                    help="RD New bounding box; buildings whose centroid falls inside are processed")
    ap.add_argument("--limit", type=int, help="process at most N buildings (quick test)")
    ap.add_argument("--pc-index", help="GeoJSON index of point-cloud tiles (outline + link)")
    ap.add_argument("--pc", nargs="+", help="point-cloud files/URLs (COPC, LAZ or LAS)")
    ap.add_argument("--cir-index", help="GeoJSON index of CIR orthophoto tiles")
    ap.add_argument("--cir", nargs="+", help="CIR orthophoto files/URLs")
    ap.add_argument("--nir-band", type=int, default=1)
    ap.add_argument("--red-band", type=int, default=2)
    ap.add_argument("--out", default="roof_passport.gpkg")
    ap.add_argument("--geojson", help="also write a WGS84 GeoJSON (for kepler.gl / web maps)")
    # tuning
    ap.add_argument("--cell", type=float, default=0.5, help="analysis grid size in m")
    ap.add_argument("--chunk", type=float, default=200, help="processing block size in m")
    ap.add_argument("--drop-classes", default="2,7,9,18",
                    help="lidar classes to ignore (2 ground, 7/18 noise, 9 water)")
    ap.add_argument("--edge-buffer", type=float, default=0.3,
                    help="shrink footprints by this much when picking points (avoids walls/neighbours)")
    ap.add_argument("--min-points", type=int, default=30)
    ap.add_argument("--plane-thr", type=float, default=0.12, help="RANSAC inlier distance (m)")
    ap.add_argument("--min-plane-pts", type=int, default=30)
    ap.add_argument("--min-plane-area", type=float, default=4.0, help="smaller planes count as obstacles (m2)")
    ap.add_argument("--max-planes", type=int, default=12)
    ap.add_argument("--max-obstacle-plane-area", type=float, default=25.0,
                    help="raised flat parts smaller than this (m2) on top of a roof count as obstacles")
    ap.add_argument("--gap-fill-cells", type=int, default=3)
    ap.add_argument("--obstacle-min-h", type=float, default=0.3, help="height above roof to count as obstacle (m)")
    ap.add_argument("--obstacle-min-pts", type=int, default=3)
    ap.add_argument("--obstacle-search-r", type=float, default=3.0)
    ap.add_argument("--obstacle-clearance-cells", type=int, default=1,
                    help="keep this many cells clear around obstacles")
    ap.add_argument("--flat-max-slope", type=float, default=10.0, help="degrees")
    ap.add_argument("--ndvi-thr", type=float, default=0.2,
                    help="NDVI above this = vegetation. Tune by looking at a few roofs!")
    ap.add_argument("--retention-l-per-m2", type=float, default=25.0,
                    help="rain held per m2 of green roof (Leeuwarden subsidy rules: 25-50 extensive)")
    ap.add_argument("--min-green-roof-m2", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    if not (a.pc_index or a.pc):
        sys.exit("Give point clouds with --pc-index or --pc")

    # sources
    pc_src = TileSource.from_index(a.pc_index, [".laz", ".las", "copc"]) if a.pc_index \
        else TileSource.from_pointcloud_files(a.pc)
    cir_src = None
    if a.cir_index:
        cir_src = TileSource.from_index(a.cir_index, [".tif", ".tiff", ".jp2", ".ecw"])
    elif a.cir:
        cir_src = TileSource.from_raster_files(a.cir)
    if cir_src is None:
        log("No CIR orthophotos given: running lidar-only (no NDVI / greenery).")

    # buildings
    bbox = tuple(a.bbox) if a.bbox else None
    log(f"Reading buildings from {a.buildings} (layer {a.layer})")
    bld = gpd.read_file(a.buildings, layer=a.layer, bbox=bbox)
    bld = to_rd(bld)
    bld["geometry"] = shapely.force_2d(bld.geometry.values)
    bld = bld[bld.geometry.notna() & ~bld.geometry.is_empty].copy()
    bld["geometry"] = bld.geometry.buffer(0)  # fix invalid rings
    cen = bld.geometry.centroid
    if bbox:
        inside = (cen.x >= bbox[0]) & (cen.x < bbox[2]) & (cen.y >= bbox[1]) & (cen.y < bbox[3])
        bld, cen = bld[inside].copy(), cen[inside]
    # only buildings covered by point cloud tiles
    pcb = pc_src.total_bounds()
    cov = (cen.x >= pcb[0]) & (cen.x < pcb[2]) & (cen.y >= pcb[1]) & (cen.y < pcb[3])
    bld, cen = bld[cov].copy(), cen[cov]
    if a.limit:
        bld, cen = bld.iloc[:a.limit].copy(), cen.iloc[:a.limit]
    bld = bld.reset_index(drop=True)
    cen = cen.reset_index(drop=True)
    if a.id_col not in bld.columns:
        bld[a.id_col] = bld.index.astype(str)
    log(f"{len(bld)} buildings to process")
    if bld.empty:
        sys.exit("No buildings found in the area covered by the point clouds.")

    pc = PointReader(pc_src, [int(c) for c in a.drop_classes.split(",") if c.strip()])
    cir = CirReader(cir_src, a.nir_band, a.red_band, a.cell) if cir_src else None
    rng = np.random.default_rng(a.seed)

    results = [None] * len(bld)
    all_obst = []
    chunk_key = list(zip((cen.x // a.chunk).astype(int), (cen.y // a.chunk).astype(int)))
    groups = {}
    for i, k in enumerate(chunk_key):
        groups.setdefault(k, []).append(i)
    t0 = time.time()
    done = 0
    for gi, (key, idx) in enumerate(sorted(groups.items())):
        sub = bld.iloc[idx]
        cb = align_bounds(tuple(sub.total_bounds + np.array([-1, -1, 1, 1])), a.cell)
        pts = pc.read(cb)
        ndvi_chunk = None
        if cir is not None:
            nir_red = cir.read(cb)
            nir, red = nir_red[0], nir_red[1]
            with np.errstate(invalid="ignore", divide="ignore"):
                ndvi_chunk = (nir - red) / (nir + red)
            ndvi_chunk[(nir + red) == 0] = np.nan
        if pts is None or len(pts["x"]) == 0:
            for i in idx:
                results[i] = dict(rp_status="no_points", rp_n_pts=0)
            done += len(idx)
            continue

        # assign points to (slightly shrunk) footprints with a fine ID raster
        fine = 0.25
        FH, FW = round((cb[3] - cb[1]) / fine), round((cb[2] - cb[0]) / fine)
        ftr = from_origin(cb[0], cb[3], fine, fine)
        shapes = []
        for j, (i, g) in enumerate(zip(idx, sub.geometry)):
            gs = g.buffer(-a.edge_buffer)
            shapes.append((gs if not gs.is_empty else g, j + 1))
        idgrid = rasterize(shapes, out_shape=(FH, FW), transform=ftr, fill=0, dtype="int32")
        c_ = ((pts["x"] - cb[0]) / fine).astype(int)
        r_ = ((cb[3] - pts["y"]) / fine).astype(int)
        ok = (c_ >= 0) & (c_ < FW) & (r_ >= 0) & (r_ < FH)
        bid = np.zeros(len(c_), dtype=np.int32)
        bid[ok] = idgrid[r_[ok], c_[ok]]
        order = np.argsort(bid, kind="stable")
        bounds_idx = np.searchsorted(bid[order], np.arange(len(idx) + 2))

        for j, i in enumerate(idx):
            sel = order[bounds_idx[j + 1]:bounds_idx[j + 2]]
            try:
                r, obs = analyze_building(pts["x"][sel], pts["y"][sel], pts["z"][sel], pts["nret"][sel],
                                          bld.geometry.iloc[i], ndvi_chunk, (cb[0], cb[3]), a, rng)
            except Exception as e:  # never let one odd building stop the run
                r, obs = dict(rp_status=f"error: {e}"[:80], rp_n_pts=int(len(sel))), []
            results[i] = r
            for o in obs:
                o["building_id"] = bld[a.id_col].iloc[i]
            all_obst.extend(obs)
        done += len(idx)
        el = time.time() - t0
        log(f"block {gi + 1}/{len(groups)}  {done}/{len(bld)} buildings  "
            f"{el:.0f}s elapsed, ~{el / done * (len(bld) - done):.0f}s left")

    pc.close()
    if cir:
        cir.close()

    import pandas as pd
    attrs = pd.DataFrame(results)
    out = pd.concat([bld.reset_index(drop=True), attrs], axis=1)
    out = gpd.GeoDataFrame(out, geometry="geometry", crs=RD)
    # buildings that failed have no flag; store 0/1 so the column stays numeric in GPKG/GeoJSON
    out["rp_green_roof_cand"] = out["rp_green_roof_cand"].map({True: 1, False: 0}).astype("Int8")
    if os.path.exists(a.out):
        os.remove(a.out)
    out.to_file(a.out, layer="roof_passport", driver="GPKG")
    if all_obst:
        og = gpd.GeoDataFrame(all_obst, geometry=[Point(o["x"], o["y"]) for o in all_obst], crs=RD)
        og.drop(columns=["x", "y"]).to_file(a.out, layer="roof_obstacles", driver="GPKG")
    if a.geojson:
        out.to_crs(4326).to_file(a.geojson, driver="GeoJSON")

    ok = out[out.rp_status == "ok"]
    log(f"Wrote {a.out}: {len(out)} buildings ({len(ok)} ok), {len(all_obst)} obstacles")
    if len(ok):
        log(f"  usable flat roof: {ok.rp_usable_flat_m2.sum():,.0f} m2 on "
            f"{int(ok.rp_green_roof_cand.sum())} green-roof candidates -> "
            f"{ok.rp_retention_l.sum() / 1000:,.0f} m3 rain storage")
        log(f"  already green: {ok.rp_green_m2.sum():,.0f} m2;  solar-suitable sloped: "
            f"{ok.rp_solar_sloped_m2.sum():,.0f} m2")
    st = out.rp_status.value_counts().to_dict()
    log(f"  status counts: {st}")


if __name__ == "__main__":
    main()
