"""
make_site.py - one site, two tabs, one look:
  index.html  Heat & façades (this repo's passport page: buildings.json, meta.json, ortho.jpg)
  roofs.html  Solar roofs (the leeuwarden-solar-roofs page: data.json, base.jpg), restyled to match

  python make_site.py <demo dir> <solar-roofs site dir> <out dir> [<profile.html> <lod-fusion outputs dir>]

With the last two, a third tab "Building profile" (Katy's lod-fusion page: sun, complexity and every
window) is added, fed with the lod-fusion outputs that use our measured walls.
"""
import json
import os
import re
import shutil
import sys

demo, solar, out = sys.argv[1:4]
profile_html = sys.argv[4] if len(sys.argv) > 5 else None
profile_dir = sys.argv[5] if len(sys.argv) > 5 else None
os.makedirs(out, exist_ok=True)
NAV_TITLE = "Facade Intelligence · Leeuwarden 2026"

# --- our page: add the tab bar
page = open(os.path.join(demo, "index.html"), encoding="utf-8").read()
nav_css = """<style>
.tabs{display:flex;gap:4px;flex-wrap:wrap;align-items:center;padding:8px 20px;background:var(--bg);border-bottom:1px solid var(--line);position:sticky;top:0;z-index:5}
.tabs b{font-family:"Space Grotesk",Inter,sans-serif;font-weight:600;margin-right:auto}
.tabs a{display:inline-flex;align-items:center;min-height:44px;padding:0 14px;color:var(--ink);text-decoration:none;border-radius:8px;font-weight:500}
.tabs a[aria-current]{background:var(--ink);color:var(--bg)}
</style>"""
TABS = [("index.html", "Heat &amp; façades"), ("roofs.html", "Solar roofs")] + ([("profile.html", "Building profile")] if profile_html else [])


def tabs(current):
    return "".join(f'<a href="{h}"{" aria-current=\"page\"" if h == current else ""}>{t}</a>' for h, t in TABS)


nav = f'<nav class="tabs" aria-label="Pages"><b>{NAV_TITLE}</b>{tabs("index.html")}</nav>'
if 'class="tabs"' not in page:
    page = page.replace("<body>\n", "<body>\n" + nav_css + "\n" + nav + "\n", 1)
open(os.path.join(out, "index.html"), "w", encoding="utf-8").write(page)
for f in ("buildings.json", "ortho.jpg"):
    shutil.copy(os.path.join(demo, f), os.path.join(out, f))
# the "roof still free for solar" total must read the same on both tabs: take it from the roofs page's own data
meta = json.load(open(os.path.join(demo, "meta.json")))
if meta.get("roof_source") == "solar_roofs":
    d = json.load(open(os.path.join(solar, "data.json")))
    meta["solar_m2"] = round(sum(b["n"] for b in d["buildings"]))
json.dump(meta, open(os.path.join(out, "meta.json"), "w"))

# --- the solar-roofs page: same fonts, colours and tab bar
r = open(os.path.join(solar, "index.html"), encoding="utf-8").read()
r = re.sub(r'<link href="https://fonts\.googleapis\.com/css2\?family=Libre\+Caslon[^"]*" rel="stylesheet">',
           '<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600&family=Inter:wght@400;500;600&display=swap" rel="stylesheet">', r)
r = r.replace('"Libre Caslon Text",Georgia,serif;font-weight:400', '"Space Grotesk",Inter,system-ui,sans-serif;font-weight:600')
r = r.replace('font:400 clamp(26px,3vw,38px)/1.1 "Libre Caslon Text",serif', 'font:600 clamp(26px,3vw,38px)/1.1 "Space Grotesk",Inter,sans-serif')
r = r.replace('font:400 24px/1.15 "Libre Caslon Text",serif', 'font:600 24px/1.15 "Space Grotesk",Inter,sans-serif')
r = r.replace("--ink:light-dark(#14161a,#e8ecec)", "--ink:light-dark(#14213d,#e9edf5)")
r = r.replace("--teal:light-dark(#0b5d63,#5fc4c9)", "--teal:light-dark(#1f5fa8,#5b9be0)")
r = r.replace("--bg:light-dark(#fff,#0d1416)", "--bg:light-dark(#fff,#0f1420)")
r = re.sub(r'<nav class="top">.*?</nav>',
           f'<nav class="top"><b>{NAV_TITLE}</b>{tabs("roofs.html")}</nav>',
           r, count=1, flags=re.S)
r = r.replace(".top a[aria-current]{background:var(--teal);color:#fff}", ".top a[aria-current]{background:var(--ink);color:var(--bg)}")
r = r.replace("<title>Usable solar roof area, Leeuwarden</title>", "<title>Solar roofs · Facade Intelligence</title>")
open(os.path.join(out, "roofs.html"), "w", encoding="utf-8").write(r)
for f in ("data.json", "base.jpg"):
    shutil.copy(os.path.join(solar, f), os.path.join(out, f))
print("site ->", out, sorted(os.listdir(out)))


def restyle(html):
    html = re.sub(r'<link href="https://fonts\.googleapis\.com/css2\?family=Libre\+Caslon[^"]*" rel="stylesheet">',
                  '<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600&family=Inter:wght@400;500;600&display=swap" rel="stylesheet">', html)
    html = html.replace('"Libre Caslon Text",Georgia,serif;font-weight:400', '"Space Grotesk",Inter,system-ui,sans-serif;font-weight:600')
    html = re.sub(r'font:400 ([^;"]*?)"Libre Caslon Text",serif', r'font:600 \1"Space Grotesk",Inter,sans-serif', html)
    html = html.replace("--ink:light-dark(#14161a,#e8ecec)", "--ink:light-dark(#14213d,#e9edf5)")
    html = html.replace("--teal:light-dark(#0b5d63,#5fc4c9)", "--teal:light-dark(#1f5fa8,#5b9be0)")
    html = html.replace("--bg:light-dark(#fff,#0d1416)", "--bg:light-dark(#fff,#0f1420)")
    html = html.replace(".top a[aria-current]{background:var(--teal);color:#fff}", ".top a[aria-current]{background:var(--ink);color:var(--bg)}")
    return html


# --- optional third tab: building profile (Katy's lod-fusion page) fed with our walls
if profile_html:
    import pandas as pd
    prof = pd.read_csv(os.path.join(profile_dir, "building_profile_solar.csv"), dtype={"bag": str})
    win = pd.read_csv(os.path.join(profile_dir, "windows_all.csv"), dtype={"bag": str})
    DIRS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]

    def cdir(t, a):
        return "up" if t < 10 or a != a else DIRS[int(((a + 22.5) % 360) // 45)]
    win["azimuth_deg"] = win.azimuth_deg.fillna(0)
    win["tilt_deg"] = win.tilt_deg.fillna(0)
    win["area_m2"] = win.area_m2.fillna(0)
    wins = {b: [[r.kind, round(float(r.tilt_deg), 1), int(round(r.azimuth_deg)) % 360, cdir(r.tilt_deg, r.azimuth_deg), round(float(r.area_m2), 2)]
                for r in g.itertuples()] for b, g in win.groupby("bag")}
    keys = ["bag", "complex_reasons", "complexity_score", "convexity", "edge_margin_m2", "excluded_m2", "existing_pv_m2",
            "facade_win_summer_kwh", "facade_window_m2", "facade_window_share", "flat_and_sloped", "floors", "is_complex",
            "n_obstacles", "n_orientations", "n_roof_parts", "n_roof_windows", "n_walls_measured", "obstacle_m2", "pv_kwh_yr",
            "roof_m2", "roof_type", "roof_win_summer_kwh", "roof_window_deducted_m2", "roof_window_m2", "too_small_m2",
            "total_glazing_m2", "usable_m2", "walls_measured_m2", "win_summer_kwh", "year", "yield_kwh_m2"]
    recs = []
    for r in prof[keys].to_dict("records"):
        r = {k: (None if isinstance(v, float) and v != v else v) for k, v in r.items()}
        r["win"] = wins.get(r["bag"], [])
        recs.append(r)
    json.dump(recs, open(os.path.join(out, "profile.json"), "w"), separators=(",", ":"))
    h = restyle(open(profile_html, encoding="utf-8").read())
    h = re.sub(r'<nav class="top">.*?</nav>', f'<nav class="top"><b>{NAV_TITLE}</b>{tabs("profile.html")}</nav>', h, count=1, flags=re.S)
    n_fac = int((prof.n_walls_measured > 0).sum())
    h = h.replace("Façades were measured in a wider box, so only some buildings here have both.",
                  f"Façade windows come from {int(prof.n_walls_measured.sum()):,} walls measured with SAM 3 on {n_fac} of the {len(prof)} buildings.")
    h = re.sub(r"<title>[^<]*</title>", "<title>Building profile · Facade Intelligence</title>", h, count=1)
    open(os.path.join(out, "profile.html"), "w", encoding="utf-8").write(h)
    print("profile tab:", len(recs), "buildings,", n_fac, "with façade data")
