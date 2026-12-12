"""
make_site.py - one site, two tabs, one look:
  index.html  Heat & façades (this repo's passport page: buildings.json, meta.json, ortho.jpg)
  roofs.html  Solar roofs (the leeuwarden-solar-roofs page: data.json, base.jpg), restyled to match

  python make_site.py <demo dir> <solar-roofs site dir> <out dir>
"""
import json
import os
import re
import shutil
import sys

demo, solar, out = sys.argv[1:4]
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
nav = f'<nav class="tabs" aria-label="Pages"><b>{NAV_TITLE}</b><a href="index.html" aria-current="page">Heat &amp; façades</a><a href="roofs.html">Solar roofs</a></nav>'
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
           f'<nav class="top"><b>{NAV_TITLE}</b><a href="index.html">Heat &amp; façades</a><a href="roofs.html" aria-current="page">Solar roofs</a></nav>',
           r, count=1, flags=re.S)
r = r.replace(".top a[aria-current]{background:var(--teal);color:#fff}", ".top a[aria-current]{background:var(--ink);color:var(--bg)}")
r = r.replace("<title>Usable solar roof area, Leeuwarden</title>", "<title>Solar roofs · Facade Intelligence</title>")
open(os.path.join(out, "roofs.html"), "w", encoding="utf-8").write(r)
for f in ("data.json", "base.jpg"):
    shutil.copy(os.path.join(solar, f), os.path.join(out, f))
print("site ->", out, sorted(os.listdir(out)))
