"""Sunlight and energy per roof part, per window, per building (unshaded, geometry only).

Usage: python3 solar_profile.py <path-to-leeuwarden-solar-roofs> <building_profile.csv> <out-dir>
Adds to the building profile:
  pv_kwh_yr          yearly PV output on the measured usable roof (panel 20% efficient, PR 0.85)
  yield_kwh_m2       in-plane sun on the usable roof, kWh/m2/yr (area-weighted)
  good_share         share of usable area that gets >= 90% of the best tilt/orientation
  win_summer_kwh     summer (May-Aug) sun on glass: facade windows + roof windows, kWh
Assumptions (stated on the demo): Leeuwarden lat 53.2 N; monthly horizontal sun close to KNMI
normals (~1,020 kWh/m2/yr); each month = mix of clear hours (Erbs split) and overcast
hours (all diffuse); isotropic sky; ground albedo 0.2. NO shading: photos are leaf-off and the
team chose not to model shade, so these are upper bounds per surface.
"""
import sys, os, sqlite3, math, json
import numpy as np, pandas as pd

REPO, PROF, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
LAT = math.radians(53.2)
MONTH_GHI = [18, 35, 75, 120, 155, 160, 155, 130, 90, 50, 22, 13]   # kWh/m2, approx. KNMI normals

# ---- hourly sun for one year
doy = np.repeat(np.arange(1, 366), 24); hr = np.tile(np.arange(24) + 0.5, 365)
month = pd.to_datetime(doy - 1, unit="D", origin="2026-01-01").month.values
decl = np.radians(23.45) * np.sin(2 * np.pi * (284 + doy) / 365)
ha = np.radians(15 * (hr - 12))
cosz = np.sin(LAT) * np.sin(decl) + np.cos(LAT) * np.cos(decl) * np.cos(ha)
up = cosz > 0.02
zen = np.arccos(np.clip(cosz, -1, 1))
az = np.arctan2(np.sin(ha), np.cos(ha) * np.sin(LAT) - np.tan(decl) * np.cos(LAT)) + np.pi  # 0 = north, clockwise
ghi_cs = np.where(up, 1098 * cosz * np.exp(-0.057 / np.maximum(cosz, 0.02)), 0)          # Haurwitz, W/m2
# months mix clear hours (clear-sky, mostly direct) and overcast hours (25% of clear-sky, all diffuse),
# with the clear fraction chosen so each month matches its horizontal total
I0 = 1367 * (1 + 0.033 * np.cos(2 * np.pi * doy / 365))
kt_cs = np.where(up, np.clip(ghi_cs / (I0 * np.maximum(cosz, 0.02)), 0, 1), 0)
fd_cs = np.where(kt_cs <= .22, 1 - .09 * kt_cs, np.where(kt_cs <= .8, .9511 - .1604 * kt_cs + 4.388 * kt_cs**2 - 16.638 * kt_cs**3 + 12.336 * kt_cs**4, .165))
fclear = np.zeros_like(ghi_cs)
for m in range(1, 13):
    sel = month == m
    r = MONTH_GHI[m - 1] * 1000 / ghi_cs[sel].sum()
    fclear[sel] = np.clip((r - 0.25) / 0.75, 0, 1)
ghi = ghi_cs * (fclear + (1 - fclear) * 0.25)
dhi = ghi_cs * (fclear * fd_cs + (1 - fclear) * 0.25)
dni = np.where(up, fclear * ghi_cs * (1 - fd_cs) / np.maximum(cosz, 0.02), 0)
summer = (month >= 5) & (month <= 8)


def poa(tilt_deg, az_deg, mask=None):
    t, a = math.radians(tilt_deg), math.radians(az_deg)
    cosi = np.cos(zen) * math.cos(t) + np.sin(zen) * math.sin(t) * np.cos(az - a)
    e = dni * np.clip(cosi, 0, None) + dhi * (1 + math.cos(t)) / 2 + ghi * 0.2 * (1 - math.cos(t)) / 2
    if mask is not None:
        e = e[mask]
    return e.sum() / 1000  # kWh/m2


# lookup grid: tilt 0..90 step 5, azimuth 0..355 step 5
tilts, azs = np.arange(0, 91, 5), np.arange(0, 360, 5)
year = np.array([[poa(t, a) for a in azs] for t in tilts])
summ = np.array([[poa(t, a, summer) for a in azs] for t in tilts])
best = year.max()
look = lambda tab, t, a: tab[int(round(min(max(t, 0), 90) / 5)), int(round((a % 360) / 5)) % 72]
print(f"horizontal {year[0,0]:.0f}, best {best:.0f} kWh/m2/yr at tilt {tilts[year.max(1).argmax()]}, vertical south {look(year,90,180):.0f}")

# ---- roof parts
c = sqlite3.connect(os.path.join(REPO, "data", "enriched_3dbag.gpkg"))
rp = pd.read_sql("select identificatie, slope_deg, azimuth_deg, usable_m2 from roof_part", c)
rp["bag"] = rp.identificatie.str.replace("NL.IMBAG.Pand.", "", regex=False)
# flat roofs (< 10 deg): panels are mounted ~13 deg east-west in NL; use the 13-deg south/east-west mean
flat = rp.slope_deg < 10
rp["yield"] = [((look(year, 13, 90) + look(year, 13, 270)) / 2) if f else look(year, s, a)
               for f, s, a in zip(flat, rp.slope_deg, rp.azimuth_deg)]
rp["kwh"] = rp.usable_m2 * rp["yield"] * 0.20 * 0.85
rp["good"] = rp.usable_m2 * (rp["yield"] >= 0.9 * best)
g = rp.groupby("bag")
sol = pd.DataFrame({"pv_kwh_yr": g.kwh.sum().round(0),
                    "yield_kwh_m2": (g.apply(lambda x: (x["yield"] * x.usable_m2).sum() / x.usable_m2.sum() if x.usable_m2.sum() else np.nan)).round(0),
                    "good_share": (g.good.sum() / g.usable_m2.sum()).round(3)})
# roof windows sit on sloped parts: use the building's mean summer sun on its sloped parts
sl = rp[~flat].copy(); sl["sum"] = [look(summ, s, a) for s, a in zip(sl.slope_deg, sl.azimuth_deg)]
sol["roofwin_summer_kwh_m2"] = sl.groupby("bag")["sum"].mean().round(0)

# ---- facade windows: vertical, facing_deg
w = pd.read_sql("select identificatie, wall_m2, facing_deg, window_share from wall", c)
w["bag"] = w.identificatie.str.replace("NL.IMBAG.Pand.", "", regex=False)
w["win_m2"] = w.wall_m2 * w.window_share
w["sum"] = [look(summ, 90, a) for a in w.facing_deg]
w["kwh"] = w.win_m2 * w["sum"]
sol["facade_win_summer_kwh"] = w.groupby("bag").kwh.sum().round(0)

df = pd.read_csv(PROF, dtype={"bag": str}).set_index("bag").join(sol)
df["roof_win_summer_kwh"] = (df.roof_window_m2 * df.roofwin_summer_kwh_m2.fillna(0)).round(0)
df["win_summer_kwh"] = (df.facade_win_summer_kwh.fillna(0) + df.roof_win_summer_kwh).round(0)
df = df.reset_index()
os.makedirs(OUT, exist_ok=True)
df.to_csv(os.path.join(OUT, "building_profile_solar.csv"), index=False)

s = dict(horizontal_kwh_m2=round(year[0, 0]), best_kwh_m2=round(best), vertical_south_summer=round(look(summ, 90, 180)),
         vertical_north_summer=round(look(summ, 90, 0)), vertical_west_summer=round(look(summ, 90, 270)),
         pv_kwh_total=round(df.pv_kwh_yr.sum()), pv_kwh_free50=round(df[(df.usable_m2 >= 50) & (df.existing_pv_m2 == 0)].pv_kwh_yr.sum()),
         good_share_all=round(float(rp.good.sum() / rp.usable_m2.sum()), 3))
for k, x in df.groupby("is_complex"):
    s[f"complex_{k}"] = dict(n=int(len(x)), kwh=round(x.pv_kwh_yr.sum()), kwh_per_usable_m2=round(x.pv_kwh_yr.sum() / x.usable_m2.sum(), 1),
                             yield_spread_p10_p90=[float(x.yield_kwh_m2.quantile(.1)), float(x.yield_kwh_m2.quantile(.9))])
m = df[df.n_walls_measured > 0]
s["glass_summer"] = dict(buildings=int(len(m)), facade_kwh=round(m.facade_win_summer_kwh.sum()), roof_kwh=round(m.roof_win_summer_kwh.sum()))
json.dump(s, open(os.path.join(OUT, "solar_summary.json"), "w"), indent=1)
print(json.dumps(s, indent=1))
