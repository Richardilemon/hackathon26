"""Combine every detection result per building + a 'complex figure' score.

Reads the team repo's outputs (read-only) and writes a new table outside the repo.
Usage: python3 combine_profile.py <path-to-leeuwarden-solar-roofs> <out-dir>
Needs: pandas, shapely.

Inputs used (all already in the repo):
  data/enriched_3dbag.gpkg  layers pand, roof_part, obstacle, wall
  site/data.json            building roof type (3DBAG), floors, build year, skylight outlines
Output: building_profile.csv, building_profile.json, summary.json
"""
import sys, os, json, re, math, sqlite3, struct
import pandas as pd
from shapely import wkb
from shapely.geometry import Polygon

REPO, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
GPKG = os.path.join(REPO, "data", "enriched_3dbag.gpkg")


def gpkg_geom(blob):
    flags = blob[3]
    env = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(flags >> 1) & 7]
    return wkb.loads(bytes(blob[8 + env:]))


def layer(name):
    c = sqlite3.connect(GPKG)
    df = pd.read_sql(f'select * from "{name}"', c)
    df["geometry"] = df.geom.map(gpkg_geom)
    df["bag"] = df.identificatie.str.replace("NL.IMBAG.Pand.", "", regex=False)
    return df.drop(columns="geom")


pand, parts, obs, walls = layer("pand"), layer("roof_part"), layer("obstacle"), layer("wall")
site = json.load(open(os.path.join(REPO, "site", "data.json")))


def svg_polys(d):
    out = []
    for sub in re.findall(r"M[^M]+", d):
        pts = [tuple(map(float, p)) for p in re.findall(r"(-?[\d.]+)[ ,](-?[\d.]+)", sub)]
        if len(pts) >= 3:
            out.append(Polygon(pts).buffer(0))
    return out


# --- roof windows: skylight outlines (site pixel space) counted inside each building outline
outl = {b["id"]: svg_polys(b["o"]) for b in site["buildings"]}
sky_src = [site["sky"]] if isinstance(site["sky"], str) else site["sky"]
sky_polys = [p for d in sky_src for p in svg_polys(d)]     # site pixels are 1 m (bbox 240 m x 400 m, 240 x 400 px)
sky_n, sky_a = {}, {}
for bid, polys in outl.items():
    inside = [q for q in sky_polys if any(p.contains(q.centroid) for p in polys)]
    sky_n[bid], sky_a[bid] = len(inside), round(sum(q.area for q in inside), 2)

meta = pd.DataFrame([dict(bag=b["id"], roof_type=b["t"], floors=b.get("fl"), year=b.get("y")) for b in site["buildings"]])

# --- roof-part geometry indicators
p = parts[parts.roof_m2 >= 2].copy()          # ignore slivers < 2 m2
p["flat"] = p.slope_deg < 10
p["az_bin"] = ((p.azimuth_deg + 22.5) // 45 % 8).astype(int)
g = p.groupby("bag")
roof = pd.DataFrame({
    "n_roof_parts": g.size(),
    "n_orientations": g.apply(lambda x: x.loc[~x.flat, "az_bin"].nunique() + (1 if x.flat.any() else 0)),
    "flat_and_sloped": g.apply(lambda x: bool(x.flat.any() and (~x.flat).any())),
    "slope_spread_deg": g.slope_deg.agg(lambda s: float(s.max() - s.min())),
})

# --- footprint shape indicators (3DBAG footprint from the pand layer)
def shape(geom):
    a, per = geom.area, geom.length
    hull = geom.convex_hull.area
    simp = geom.simplify(0.5)
    polys = getattr(simp, "geoms", [simp])
    corners = sum(len(q.exterior.coords) - 1 for q in polys)
    return pd.Series(dict(footprint_m2=round(a, 1),
                          compactness=round(4 * math.pi * a / per ** 2, 3) if per else None,
                          convexity=round(a / hull, 3) if hull else None,
                          n_corners=corners))
fp = pand.set_index("bag").geometry.apply(shape)

# --- obstacles per building
o = obs.groupby("bag").agg(n_obstacles=("area_m2", "size"), obstacle_pieces_m2=("area_m2", "sum"))

# --- façade windows per building (only walls that were measured)
walls["window_m2"] = walls.window_share * walls.wall_m2
w = walls.groupby("bag").agg(n_walls_measured=("wall_m2", "size"), walls_measured_m2=("wall_m2", "sum"),
                             facade_window_m2=("window_m2", "sum"), facade_openings=("n_openings", "sum"))
w["facade_window_share"] = (w.facade_window_m2 / w.walls_measured_m2).round(3)

# --- combine
df = (pand.drop(columns=["geometry", "identificatie", "fid"]).set_index("bag")
      .join(meta.set_index("bag")).join(roof).join(fp).join(o).join(w))
df["n_roof_windows"] = pd.Series(sky_n)
df["roof_window_m2"] = pd.Series(sky_a).fillna(0)          # plan area of detected skylights
df = df.rename(columns={"skylight_m2": "roof_window_deducted_m2"})  # part deducted from usable roof by the pipeline
for c in ["n_obstacles", "obstacle_pieces_m2", "n_walls_measured", "walls_measured_m2", "facade_window_m2",
          "facade_openings", "n_roof_windows", "roof_window_m2"]:
    df[c] = df[c].fillna(0)
df["obstacles_per_100m2"] = (100 * df.n_obstacles / df.roof_m2).round(2)
df["has_existing_pv"] = df.existing_pv_m2 > 0
df["total_glazing_m2"] = (df.facade_window_m2 + df.roof_window_m2).round(1)  # only meaningful where walls were measured
df["roof_share_of_glazing"] = (df.roof_window_m2 / df.total_glazing_m2).where(df.n_walls_measured > 0).round(3)

# --- complex-figure score: mean percentile rank of 5 indicators (0 = simplest, 1 = most complex)
ind = pd.DataFrame({
    "parts": df.n_roof_parts.fillna(0),
    "orient": df.n_orientations.fillna(0),
    "concave": 1 - df.convexity,
    "corners": df.n_corners,
    "objects": df.obstacles_per_100m2 + 100 * df.n_roof_windows / df.roof_m2,
})
df["complexity_score"] = ind.rank(pct=True).mean(axis=1).round(3)
rules = ((df.n_roof_parts >= 6).astype(int) + (df.n_orientations >= 3).astype(int)
         + (df.convexity < 0.85).astype(int) + df.flat_and_sloped.fillna(False).astype(int))
df["complex_reasons"] = (
    (df.n_roof_parts >= 6).map({True: "many roof parts;", False: ""})
    + (df.n_orientations >= 3).map({True: "3+ roof directions;", False: ""})
    + (df.convexity < 0.85).map({True: "irregular footprint;", False: ""})
    + df.flat_and_sloped.fillna(False).map({True: "flat+sloped mix;", False: ""}))
df["is_complex"] = rules >= 2
df["complex_class"] = pd.cut(df.complexity_score, [0, 1/3, 2/3, 1.0001], labels=["simple", "medium", "complex"], right=False)

df = df.round(3).reset_index().rename(columns={"index": "bag"})
df.to_csv(os.path.join(OUT, "building_profile.csv"), index=False)
df.to_json(os.path.join(OUT, "building_profile.json"), orient="records", indent=1)

# --- summary for the story
s = {}
s["buildings"] = len(df)
s["is_complex"] = int(df.is_complex.sum())
by = df.groupby("is_complex")
s["by_complex_flag"] = {str(k): dict(
    n=int(len(x)), roof_m2=round(x.roof_m2.sum()), usable_m2=round(x.usable_m2.sum()),
    usable_share_of_roof=round(x.usable_m2.sum() / x.roof_m2.sum(), 3),
    obstacle_share_after_edges=round(x.obstacle_m2.sum() / (x.roof_m2 - x.excluded_m2 - x.edge_margin_m2).sum(), 3),
    edge_share=round(x.edge_margin_m2.sum() / x.roof_m2.sum(), 3),
    median_obstacles_per_100m2=float(x.obstacles_per_100m2.median()),
    roof_windows=int(x.n_roof_windows.sum()),
    with_pv=int(x.has_existing_pv.sum())) for k, x in by}
s["by_class"] = {str(k): dict(n=int(len(x)), usable_share_of_roof=round(x.usable_m2.sum() / x.roof_m2.sum(), 3),
                              median_usable_share=float(x.usable_share_of_roof.median()))
                 for k, x in df.groupby("complex_class", observed=True)}
m = df[df.n_walls_measured > 0]
s["glazing_where_walls_measured"] = dict(buildings=int(len(m)), facade_window_m2=round(m.facade_window_m2.sum()),
                                          roof_window_m2=round(m.roof_window_m2.sum(), 1))
s["roof_windows_total"] = dict(count=int(df.n_roof_windows.sum()), m2=round(df.roof_window_m2.sum(), 1),
                               buildings=int((df.n_roof_windows > 0).sum()))
free = df[(df.usable_m2 >= 50) & ~df.has_existing_pv]
s["free_roofs_50m2_no_pv"] = dict(n=int(len(free)), m2=round(free.usable_m2.sum()), complex=int(free.is_complex.sum()))
json.dump(s, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print(json.dumps(s, indent=1))
