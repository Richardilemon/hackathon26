"""make_demo_data.py - turn passport.gpkg + passport_walls.csv into the demo page's data:
buildings.json (one record per line) and meta.json (map size, headline numbers).

  python make_demo_data.py <demo dir> [xmin ymin xmax ymax]"""
import json
import sys

import numpy as np
import pandas as pd
import geopandas as gpd

out_dir = sys.argv[1] if len(sys.argv) > 1 else "demo"
bb = [float(v) for v in sys.argv[2:6]] if len(sys.argv) >= 6 else [184000, 578000, 184300, 578300]
X0, Y0, X1, Y1 = bb[0] - 10, bb[1] - 10, bb[2] + 10, bb[3] + 10      # the map shows a 10 m margin
g = gpd.read_file(f"{out_dir}/passport.gpkg", layer="passport")
w = pd.read_csv(f"{out_dir}/passport_walls.csv")


def ring(r):
    return [[round(x - X0, 1), round(Y1 - y, 1)] for x, y in np.asarray(r.coords)[:-1]]


def num(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else v


B = []
for _, b in g.iterrows():
    geoms = getattr(b.geometry, "geoms", [b.geometry])
    polys = [[ring(p.exterior)] + [ring(i) for i in p.interiors] for p in geoms]
    ww = w[w.building == b.id].sort_values("facing_deg")
    walls = [dict(f=round(x.facing_deg), w=round(x.width_m, 1), h=round(x.height_m, 1), a=round(x.area_m2, 1),
                  g=None if pd.isna(x.glass_frac) else round(x.glass_frac, 2), n=int(x.n_windows),
                  bx=json.loads(x.boxes), cam=x.photo.split("_")[-2], ang=round(x.view_angle_deg), vis=round(x.visible_frac, 2),
                  sh=round(x.tree_shade, 2),
                  mc=None if "n_windows_mistral" not in x or pd.isna(x.n_windows_mistral) else int(x.n_windows_mistral))
             for _, x in ww.iterrows()]
    B.append(dict(id=b.id.split(".")[-1], p=polys, yr=num(b.year), fl=num(b.floors), hm=num(b.height_m), fa=num(b.floor_m2),
                  rt=b.roof_type, hs=num(b.heat_score), dr=json.loads(b.drivers), ac=json.loads(b.actions), ob_=int(b.outbuilding),
                  sol=num(b.solar_m2), pv=num(b.get("pv_m2")), fl_m2=num(b.flat_m2), gc=int(b.green_cand), uf=num(b.usable_flat_m2), ob=num(b.obstacles),
                  sg=num(b.sun_glass_m2), gl=num(b.glass_m2), win=num(b.windows), ts=num(b.tree_shade),
                  wo=num(b.wall_outer_m2), ws=num(b.wall_seen_m2), sv=num(b.street_views), kwh=num(b.get("pv_kwh_yr")), cx=num(b.get("is_complex")), cxs=num(b.get("complexity")),
                  cxr=b.get("complex_reasons") if isinstance(b.get("complex_reasons"), str) else None, sb=(b.street_best if isinstance(b.street_best, str) else None), walls=walls))
with open(f"{out_dir}/buildings.json", "w") as f:
    f.write("[\n" + ",\n".join(json.dumps(x, separators=(",", ":")) for x in B) + "\n]\n")
ok = [x for x in B if x["hs"] is not None]
# "hot" = the top 10 % of scored homes (the score scale depends on the window source, a fixed cut-off does not)
cut = float(np.percentile([x["hs"] for x in ok], 90)) if ok else 0
hot = [x for x in ok if x["hs"] >= cut]
rest = [x for x in ok if x["hs"] < cut]


def med(xs):
    return float(np.median(xs)) if xs else None


def story(hot, rest):
    """One plain sentence on how the hottest homes differ, from the data."""
    if not hot or not rest:
        return ""
    yh, yr = med([x["yr"] for x in hot if x["yr"]]), med([x["yr"] for x in rest if x["yr"]])
    fh, fr = med([x["fl"] for x in hot if x["fl"]]), med([x["fl"] for x in rest if x["fl"]])
    sh, sr = med([x["ts"] for x in hot if x["ts"] is not None]), med([x["ts"] for x in rest if x["ts"] is not None])
    parts = []
    if yh and yr and abs(yh - yr) <= 5 and fh and fr and abs(fh - fr) <= 0.5:
        parts.append(f"They were built around the same time as the rest (median {yh:.0f}) and have as many floors.")
    elif yh and yr:
        parts.append(f"Their median building year is {yh:.0f}, against {yr:.0f} for the rest.")
    if sh is not None and sr is not None and sr - sh >= 0.05:
        parts.append("They also have fewer trees in front of their sunny walls.")
    return " ".join(parts) + " "


meta = dict(bbox=[X0, Y0, X1, Y1], story=story(hot, rest), w=X1 - X0, h=Y1 - Y0, source=str(g.window_source.iloc[0]),
            n_buildings=len(B), n_scored=len(ok), n_hot=len(hot),
            n_walls=sum(len(x["walls"]) for x in B), n_windows=int(sum(x["win"] or 0 for x in B)),
            solar_m2=round(sum(x["sol"] or 0 for x in B)), green_roofs=sum(x["gc"] for x in B),
            pv_m2=round(sum(x["pv"] or 0 for x in B)), roof_source="solar_roofs" if "roof_source" in g and (g.roof_source == "solar_roofs").any() else "roof_passport",
            sun_glass_hot=med([x["sg"] / x["fa"] for x in hot if x["fa"]]),
            sun_glass_rest=med([x["sg"] / x["fa"] for x in rest if x["fa"]]))
json.dump(meta, open(f"{out_dir}/meta.json", "w"))
print(len(B), "buildings,", len(ok), "scored,", sum(x["ob_"] for x in B), "outbuildings; source", g.window_source.iloc[0])
print("top scores:", sorted([x["hs"] for x in ok])[-10:])
