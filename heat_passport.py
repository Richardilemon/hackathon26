"""
heat_passport.py - one record per building: sun-facing glass (from the walls), roof (from
roof_passport), tree shade in front of the sunny walls (CIR NDVI + AHN6 surface model),
street-photo coverage (Mapillary, optional), a 0-100 overheating indicator with its drivers,
and concrete actions (shading, solar, green roof).

The indicator is a relative screening score for one neighbourhood, not a TOjuli/NTA 8800
calculation: it ranks buildings by how much summer sun their glass and roof catch per m2 of
floor, minus the shade they already get.
"""
import argparse
import json
import math
import os
import pickle
import sys

import numpy as np
import pandas as pd
import geopandas as gpd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# relative summer sun on a vertical wall by compass facing (afternoon weighted, NL July)
SUN = {0: 0.30, 45: 0.40, 90: 0.75, 135: 0.90, 180: 1.00, 225: 1.05, 270: 1.00, 315: 0.55}


def sun_factor(facing):
    k = [0, 45, 90, 135, 180, 225, 270, 315, 360]
    v = [SUN[x % 360] for x in k]
    return float(np.interp(facing % 360, k, v))


def compass(f):
    return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int(((f + 22.5) % 360) // 45)]


def tree_shade(walls, sm, footprints):
    """Share of the 1-8 m strip in front of each wall that is tree canopy: surface model more
    than 3 m above the wall foot and not inside a building footprint. (NDVI from the CIR photo
    is no use here: it was flown in spring, with the trees still bare.)"""
    from rasterio import features
    from rasterio.transform import from_origin
    tr = from_origin(sm.x0, sm.y0 + sm.H * sm.cell, sm.cell, sm.cell)
    bld = features.rasterize(((g, 1) for g in footprints.buffer(0.5).geometry), out_shape=(sm.H, sm.W),
                             transform=tr, fill=0, dtype="uint8")[::-1]       # row 0 = south, like sm.dsm
    out = []
    for _, w in walls.iterrows():
        n = np.array([math.sin(math.radians(w.facing_deg)), math.cos(math.radians(w.facing_deg))])
        u = np.array([-n[1], n[0]])
        c = np.array([w.cx, w.cy])
        ss = np.linspace(-w.width_m / 2, w.width_m / 2, max(2, int(w.width_m)))
        dd = np.arange(1.0, 8.1, 1.0)
        S, D = np.meshgrid(ss, dd)
        P = c + S.ravel()[:, None] * u + D.ravel()[:, None] * n
        col = np.clip(((P[:, 0] - sm.x0) / sm.cell).astype(int), 0, sm.W - 1)
        row = np.clip(((P[:, 1] - sm.y0) / sm.cell).astype(int), 0, sm.H - 1)
        canopy = (sm.dsm[row, col] > w.z_min + 3) & (bld[row, col] == 0)
        out.append(float(canopy.mean()))
    return out


def link_mapillary(walls, pts_path, max_d=40, fov=35):
    """Street photos that look at each wall: within max_d m, in front of it, and (unless 360)
    with the wall centre within +-fov degrees of the camera heading."""
    pts = gpd.read_file(pts_path).to_crs(28992)
    px, py = pts.geometry.x.values, pts.geometry.y.values
    hd = pts["heading"].astype(float).values
    pano = pts["is_pano"].astype(bool).values
    res = []
    for _, w in walls.iterrows():
        dx, dy = px - w.cx, py - w.cy
        d = np.hypot(dx, dy)
        nx, ny = math.sin(math.radians(w.facing_deg)), math.cos(math.radians(w.facing_deg))
        front = (dx * nx + dy * ny) > 2
        bearing_to_wall = (np.degrees(np.arctan2(-dx, -dy)) + 360) % 360
        aim = np.abs((bearing_to_wall - hd + 180) % 360 - 180) <= fov
        ok = (d <= max_d) & front & (pano | aim)
        idx = np.where(ok)[0]
        best = idx[np.argmin(d[idx])] if len(idx) else None
        res.append((len(idx), None if best is None else str(pts.iloc[best]["id"]),
                    None if best is None else str(pts.iloc[best].get("date", ""))[:10]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--walls-dir", required=True)
    ap.add_argument("--walls-pkl", required=True, help="frames pickle (for wall centres)")
    ap.add_argument("--roofs", required=True, help="roof_passport GeoPackage")
    ap.add_argument("--dsm", required=True)
    ap.add_argument("--mapillary", help="mapillary_points.geojson from mapillary_coverage.py")
    ap.add_argument("--solar-roofs", help="enriched_3dbag.gpkg from the leeuwarden-solar-roofs pipeline: its net usable "
                    "roof per building (after edge strips, obstacles, skylights and existing panels) replaces ours")
    ap.add_argument("--profile", help="building_profile_solar.csv from lod-fusion: complexity score and solar yield per building")
    ap.add_argument("--windows", help="window file to use, e.g. windows_sam_sam3.csv (default: windows_mistral.csv, else windows_baseline.csv)")
    ap.add_argument("--out", default="passport")
    a = ap.parse_args()

    if a.windows:
        src = os.path.basename(a.windows).replace("windows_", "").replace(".csv", "")
        walls = pd.read_csv(a.windows if os.path.exists(a.windows) else os.path.join(a.walls_dir, a.windows))
    else:
        src = "mistral" if os.path.exists(os.path.join(a.walls_dir, "windows_mistral.csv")) else "baseline"
        walls = pd.read_csv(os.path.join(a.walls_dir, f"windows_{src}.csv"))
    frames = {(bid, k): fr for bid, k, fr in pickle.load(open(a.walls_pkl, "rb"))}
    cx, cy = [], []
    for _, w in walls.iterrows():
        fr = frames[(w.building, w.wall)]
        c = fr["o"][:2] + fr["u"][:2] * (fr["s"].min() + fr["s"].max()) / 2
        cx.append(c[0]); cy.append(c[1])
    walls["cx"], walls["cy"] = cx, cy
    sm = pickle.load(open(a.dsm, "rb"))
    roofs = gpd.read_file(a.roofs, layer="roof_passport")
    ext = None
    if a.solar_roofs:
        ext = gpd.read_file(a.solar_roofs, layer="pand").drop(columns="geometry").set_index("identificatie")
    walls["tree_shade"] = tree_shade(walls, sm, roofs)
    if a.mapillary:
        mly = link_mapillary(walls, a.mapillary)
        walls["street_views"] = [m[0] for m in mly]
        walls["street_best"] = [m[1] for m in mly]
        walls["street_date"] = [m[2] for m in mly]
    walls["sun"] = walls.facing_deg.map(sun_factor)
    walls["sunny"] = walls.sun >= 0.85
    walls["glass_m2"] = walls.glass_m2.fillna(0)
    walls["sun_glass_m2"] = walls.glass_m2 * walls.sun * (1 - 0.6 * walls.tree_shade)
    walls.to_csv(f"{a.out}_walls.csv", index=False)

    prof = None
    if a.profile:
        prof = pd.read_csv(a.profile, dtype={"bag": str}).set_index("bag")
    rows = []
    for _, b in roofs.iterrows():
        bid = b.identificatie
        w = walls[walls.building == bid]
        h_est = float(b.b3_h_dak_70p - b.b3_h_maaiveld) if pd.notna(b.get("b3_h_dak_70p")) and pd.notna(b.get("b3_h_maaiveld")) else np.nan
        if pd.notna(b.get("b3_bouwlagen")) and b.b3_bouwlagen > 0:
            floors = int(b.b3_bouwlagen)
        else:                                   # 3DBAG has no floor count here: estimate ~3 m per floor
            floors = max(1, int(round(h_est / 3.0))) if not np.isnan(h_est) else 1
        foot = float(b.b3_opp_grond) if pd.notna(b.get("b3_opp_grond")) else float(b.geometry.area)
        floor_area = max(foot * floors, 1.0)
        outer = float(b.b3_opp_buitenmuur) if pd.notna(b.get("b3_opp_buitenmuur")) else np.nan
        seen = float(w.area_m2.sum())
        glass = float(w.glass_m2.sum())
        by_dir = {}
        for _, x in w.iterrows():
            d = compass(x.facing_deg)
            by_dir.setdefault(d, [0.0, 0.0])
            by_dir[d][0] += x.glass_m2
            by_dir[d][1] += x.area_m2
        sun_glass = float(w.sun_glass_m2.sum())
        sunny = w[w.sunny]
        shade = float((sunny.tree_shade * sunny.area_m2).sum() / sunny.area_m2.sum()) if len(sunny) else np.nan
        flat = float(b.rp_flat_m2 or 0) if pd.notna(b.get("rp_flat_m2")) else 0.0
        sloped = float(b.rp_sloped_m2 or 0) if pd.notna(b.get("rp_sloped_m2")) else 0.0
        green = float(b.rp_green_m2 or 0) if pd.notna(b.get("rp_green_m2")) else 0.0
        # roof heat on the top floor: flat (dark) roofs count fully, pitched roofs 60 %
        roof_heat = (max(flat - green, 0) + 0.6 * sloped) / max(foot, 1.0)
        G = min(1.0, (sun_glass / floor_area) / 0.20)
        Rr = min(1.0, roof_heat / max(floors, 1))
        Sh = 0.0 if np.isnan(shade) else shade
        height = float(b.b3_h_dak_max - b.b3_h_maaiveld) if pd.notna(b.get("b3_h_dak_max")) and pd.notna(b.get("b3_h_maaiveld")) else np.nan
        # garages, sheds and storage boxes (under 40 m², or one floor under 60 m² and 4.5 m): no heat score
        outbuilding = foot < 40 or (floors == 1 and foot < 60 and (np.isnan(height) or height < 4.5))
        measured = len(w) > 0 and not outbuilding
        score = round(100 * (0.55 * G + 0.30 * Rr + 0.15 * (1 - Sh))) if measured else None
        drivers = []
        if measured:
            parts = {"sun-facing glass": 0.55 * G, "roof heat on top floor": 0.30 * Rr, "little tree shade": 0.15 * (1 - Sh)}
            drivers = [k for k, v in sorted(parts.items(), key=lambda t: -t[1]) if v > 0.08][:2]
        sw_glass = float(w[(w.facing_deg >= 135) & (w.facing_deg <= 285)].eval("glass_m2 * (1 - tree_shade)").sum()) if measured else 0.0
        solar_m2 = float(round(b.rp_solar_sloped_m2 or 0)) if pd.notna(b.get("rp_solar_sloped_m2")) else 0.0
        pv_m2, roof_src = None, "roof_passport"
        if ext is not None:
            if bid in ext.index:
                e = ext.loc[bid]
                solar_m2, pv_m2, roof_src = float(e.usable_m2), float(round(e.existing_pv_m2, 1)), "solar_roofs"
            else:
                solar_m2, roof_src = 0.0, "none"        # outside the solar-roofs area: don't mix two definitions
        actions = []
        if sw_glass >= 2:
            actions.append(f"Outdoor screens on {sw_glass:.0f} m² of south/west glass")
        pr = prof.loc[bid.split(".")[-1]] if prof is not None and bid.split(".")[-1] in prof.index else None
        pv_kwh = float(pr.pv_kwh_yr) if pr is not None and pd.notna(pr.pv_kwh_yr) else solar_m2 * 0.2 * 900
        if solar_m2 >= 8:
            what = "More solar panels" if pv_m2 and pv_m2 > 1 else "Solar panels"
            actions.append(f"{what}: up to ~{pv_kwh:,.0f} kWh/yr on {int(solar_m2 + 0.5)} m² still free")
        if b.get("rp_green_roof_cand") == 1:
            actions.append(f"Green roof on {b.rp_usable_flat_m2:.0f} m² (stores ~{b.rp_retention_l:.0f} L of rain)")
        if measured and (np.isnan(shade) or shade < 0.15) and len(sunny):
            actions.append("A tree or climber on the sunny side")
        rows.append(dict(
            id=bid, year=int(b.oorspronkelijkbouwjaar) if pd.notna(b.get("oorspronkelijkbouwjaar")) else None,
            floors=floors, height_m=round(float(b.b3_h_dak_max - b.b3_h_maaiveld), 1) if pd.notna(b.get("b3_h_dak_max")) and pd.notna(b.get("b3_h_maaiveld")) else None,
            floor_m2=round(floor_area), roof_type=b.get("b3_dak_type"),
            walls_seen=len(w), wall_seen_m2=round(seen), wall_outer_m2=None if np.isnan(outer) else round(outer),
            windows=int(w.n_windows.sum()) if measured else None, glass_m2=round(glass, 1) if measured else None,
            glass_by_dir={k: [round(v[0], 1), round(v[1])] for k, v in by_dir.items()},
            sun_glass_m2=round(sun_glass, 1), tree_shade=None if np.isnan(shade) else round(shade, 2),
            solar_m2=round(solar_m2, 1), pv_m2=pv_m2, roof_source=roof_src, flat_m2=round(flat), green_cand=int(b.get("rp_green_roof_cand") == 1),
            usable_flat_m2=round(float(b.rp_usable_flat_m2 or 0)) if pd.notna(b.get("rp_usable_flat_m2")) else 0,
            obstacles=int(b.rp_n_obst) if pd.notna(b.get("rp_n_obst")) else 0,
            street_views=int(w.street_views.sum()) if "street_views" in w and measured else None,
            street_best=(w.dropna(subset=["street_best"]).street_best.iloc[0] if "street_best" in w and w.street_best.notna().any() else None),
            pv_kwh_yr=None if pr is None or pd.isna(pr.pv_kwh_yr) else round(float(pr.pv_kwh_yr)),
            complexity=None if pr is None or pd.isna(pr.complexity_score) else round(float(pr.complexity_score), 2),
            is_complex=None if pr is None else int(bool(pr.is_complex)),
            complex_reasons=None if pr is None or pd.isna(pr.complex_reasons) else str(pr.complex_reasons).strip(";").replace(";", ", "),
            heat_score=score, drivers=drivers, actions=actions, window_source=src, outbuilding=int(outbuilding),
            geometry=b.geometry))
    g = gpd.GeoDataFrame(rows, geometry="geometry", crs=28992)
    g2 = g.copy()
    for c in ("glass_by_dir", "drivers", "actions"):
        g2[c] = g2[c].map(json.dumps)
    g2.to_file(f"{a.out}.gpkg", layer="passport", driver="GPKG")
    ok = g[g.heat_score.notna()]
    print(f"{len(g)} buildings, {len(ok)} with walls measured (window source: {src})")
    print("heat score quartiles:", ok.heat_score.quantile([0.25, 0.5, 0.75]).tolist())


if __name__ == "__main__":
    main()
