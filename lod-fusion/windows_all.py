"""Every window per building with its tilt and direction (Leeuwarden team outputs, read-only).

Usage: python3 windows_all.py <path-to-leeuwarden-solar-roofs> <out-dir>
Window kinds:
  roof_window      skylight detected by the team on a sloped roof part -> tilt/azimuth of that part
  flat_roof_light  dome / roof light on a flat part: a lidar obstacle piece that is small, compact and
                   clearly brighter than the roof around it in the 2026 photo -> tilt 0
  dormer_window    lidar obstacle piece on a sloped part, 3-25 m2 (dormer) -> window vertical (90 deg),
                   facing the roof part's direction
  facade           façade windows per measured wall -> tilt 90, wall facing
Needs: pandas, numpy, shapely, pillow.
"""
import sys, os, re, json, sqlite3, math
import numpy as np, pandas as pd
from shapely import wkb
from shapely.geometry import Polygon
from shapely.strtree import STRtree
from PIL import Image

REPO, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
G = os.path.join(REPO, "data", "enriched_3dbag.gpkg")
site = json.load(open(os.path.join(REPO, "site", "data.json")))
X0, Y0, X1, Y1 = site["bbox"]


def geom(b):
    env = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(b[3] >> 1) & 7]
    return wkb.loads(bytes(b[8 + env:]))


def layer(n):
    df = pd.read_sql(f'select * from "{n}"', sqlite3.connect(G))
    df["geometry"] = df.geom.map(geom)
    df["bag"] = df.identificatie.str.replace("NL.IMBAG.Pand.", "", regex=False)
    return df.drop(columns="geom")


parts, obs, walls = layer("roof_part"), layer("obstacle"), layer("wall")
tree = STRtree(list(parts.geometry))


def part_of(pt):
    for i in tree.query(pt):
        if parts.geometry.iloc[i].contains(pt):
            return parts.iloc[i]
    return None


# photo (15 cm) -> grey brightness sampled in RD
img = np.asarray(Image.open(os.path.join(REPO, "site", "base.jpg")).convert("L"), dtype=np.float32)
H, W = img.shape
sx, sy = W / (X1 - X0), H / (Y1 - Y0)


def mean_in(poly):
    if poly.is_empty:
        return np.nan
    a, b, c, d = poly.bounds
    i0, i1 = max(0, int((Y1 - d) * sy)), min(H, int((Y1 - b) * sy) + 1)
    j0, j1 = max(0, int((a - X0) * sx)), min(W, int((c - X0) * sx) + 1)
    if i1 <= i0 or j1 <= j0:
        return np.nan
    jj, ii = np.meshgrid(np.arange(j0, j1), np.arange(i0, i1))
    xs, ys = X0 + (jj + .5) / sx, Y1 - (ii + .5) / sy
    import shapely
    m = shapely.contains_xy(poly, xs, ys)
    return float(img[i0:i1, j0:j1][m].mean()) if m.any() else np.nan


rows = []

# 1. skylights on sloped roofs (team detection, site pixel space = 1 m)
src = site["sky"] if isinstance(site["sky"], str) else "".join(site["sky"])
for sub in re.findall(r"M[^M]+", src):
    pts = [(X0 + float(x), Y1 - float(y)) for x, y in re.findall(r"(-?[\d.]+)[ ,](-?[\d.]+)", sub)]
    if len(pts) < 3:
        continue
    pg = Polygon(pts).buffer(0)
    p = part_of(pg.centroid)
    if p is None:
        continue
    rows.append(dict(bag=p.bag, kind="roof_window", tilt_deg=float(p.slope_deg), azimuth_deg=int(p.azimuth_deg),
                     area_m2=round(pg.area / math.cos(math.radians(p.slope_deg)), 2), x=round(pg.centroid.x, 1),
                     y=round(pg.centroid.y, 1), source="team skylight rule (photo)", confidence="detected"))

# 2./3. obstacle pieces -> flat-roof lights and dormers
cand = []
for o in obs.itertuples():
    if o.kind != "object":
        continue
    g = o.geometry.buffer(0)
    p = part_of(g.representative_point())
    if p is None:
        continue
    comp = 4 * math.pi * g.area / g.length ** 2 if g.length else 0
    ring = g.buffer(1.0).difference(g.buffer(0.3)).intersection(p.geometry.buffer(0))
    inside, around = mean_in(g.buffer(-0.15) if g.area > 1 else g), mean_in(ring)
    cand.append(dict(bag=o.bag, slope=p.slope_deg, az=p.azimuth_deg, area=g.area, comp=comp,
                     contrast=inside - around, x=g.centroid.x, y=g.centroid.y))
cd = pd.DataFrame(cand)
cd.to_csv(os.path.join(OUT, "obstacle_features.csv"), index=False)
for c in cd.itertuples():
    if c.slope < 10 and 0.6 <= c.area <= 8 and c.comp >= 0.45 and c.contrast >= 25:
        rows.append(dict(bag=c.bag, kind="flat_roof_light", tilt_deg=0.0, azimuth_deg=None, area_m2=round(c.area, 2),
                         x=round(c.x, 1), y=round(c.y, 1), source="lidar obstacle + bright in photo", confidence="likely"))
    elif c.slope >= 20 and 3 <= c.area <= 25:
        rows.append(dict(bag=c.bag, kind="dormer_window", tilt_deg=90.0, azimuth_deg=int(c.az), area_m2=None,
                         x=round(c.x, 1), y=round(c.y, 1), source="lidar obstacle on sloped roof (dormer)", confidence="likely"))

# 4. façade windows per measured wall
for w in walls.itertuples():
    c = w.geometry.centroid
    rows.append(dict(bag=w.bag, kind="facade", tilt_deg=90.0, azimuth_deg=int(w.facing_deg),
                     area_m2=round(w.wall_m2 * w.window_share, 1), x=round(c.x, 1), y=round(c.y, 1),
                     source=f"oblique photo, {int(w.n_openings)} openings on wall {w.wall_plane}", confidence="detected"))

win = pd.DataFrame(rows)
win.to_csv(os.path.join(OUT, "windows_all.csv"), index=False)
DIRS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
win["dir"] = win.azimuth_deg.map(lambda a: DIRS[int((a + 22.5) // 45) % 8] if pd.notna(a) else "up")
summ = dict(by_kind=win.groupby("kind").agg(n=("bag", "size"), buildings=("bag", "nunique"), m2=("area_m2", "sum")).round(1).reset_index().to_dict("records"),
            roof_by_dir=win[win.kind != "facade"].groupby("dir").size().to_dict(),
            facade_by_dir=win[win.kind == "facade"].groupby("dir").area_m2.sum().round(0).to_dict())
json.dump(summ, open(os.path.join(OUT, "windows_summary.json"), "w"), indent=1, default=str)
print(json.dumps(summ, indent=1, default=str))
