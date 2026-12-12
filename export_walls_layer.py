"""export_walls_layer.py - our measured walls as a GeoPackage 'wall' layer in the same schema as the
leeuwarden-solar-roofs enriched_3dbag.gpkg (so combine_profile.py and other team code can read it).

  python export_walls_layer.py <work dir> <out.gpkg>
"""
import pickle
import sys

import pandas as pd
import geopandas as gpd
from shapely.geometry import LineString

work, out = sys.argv[1], sys.argv[2]
w = pd.read_csv(f"{work}/demo/passport_walls.csv")
mis = pd.read_csv(f"{work}/walls/windows_mistral.csv").set_index("file")
frames = {(b, k): fr for b, k, fr in pickle.load(open(f"{work}/walls.pkl", "rb"))}
rows = []
for _, r in w.iterrows():
    fr = frames[(r.building, r.wall)]
    s0, s1 = fr["s"].min(), fr["s"].max()
    a, b = fr["o"][:2] + fr["u"][:2] * s0, fr["o"][:2] + fr["u"][:2] * s1
    sam = None if pd.isna(r.glass_frac) else float(r.glass_frac)
    m = mis.loc[r.file] if r.file in mis.index else None
    mg = None if m is None or pd.isna(m.glass_frac) or bool(m.not_a_wall) else float(m.glass_frac)
    shares = [x for x in (sam, mg) if x is not None]
    flags = []
    if m is not None and not pd.isna(m.n_windows) and abs(int(m.n_windows) - int(r.n_windows)) >= 3:
        flags.append(f"Mistral counts {int(m.n_windows)} windows, SAM {int(r.n_windows)}")
    if r.visible_frac < 0.7:
        flags.append(f"only {r.visible_frac:.0%} of the wall visible")
    rows.append(dict(
        identificatie=r.building, wall_plane=int(r.wall), wall_m2=round(float(r.area_m2), 1),
        facing_deg=round(float(r.facing_deg), 1),
        window_share=None if sam is None else round(sam, 3),
        window_share_min=round(min(shares), 3) if shares else None, window_share_max=round(max(shares), 3) if shares else None,
        n_openings=int(r.n_windows), solid_wall_m2=None if sam is None else round(float(r.area_m2) * (1 - sam), 1),
        n_photos=1, flags="; ".join(flags), reviewed=0, view_angle_deg=float(r.view_angle_deg), visible_frac=float(r.visible_frac),
        method="Facade Intelligence: 3DBAG wall straightened from 2026 oblique photo (3 cm/px), SAM 3 window masks; "
               "min/max = SAM 3 vs Mistral Large 3", geometry=LineString([tuple(a), tuple(b)])))
g = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:28992")
g.to_file(out, layer="wall", driver="GPKG")
print(f"{len(g)} walls on {g.identificatie.nunique()} buildings -> {out}")
