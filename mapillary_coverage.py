#!/usr/bin/env python3
"""
mapillary_coverage.py - how good is Mapillary street-level coverage in our demo area?

Prints a short summary (how many images, how many 360 panoramas, which years and
months, how many from summer) and writes:
  mapillary_points.geojson   one point per image (RD New, EPSG:28992), for QGIS
  mapillary_views.geojson    a 25 m line per normal photo in the direction it looks
  samples/                   a few summer photos to eyeball (are facades visible?)

The token is read from the MAPILLARY_TOKEN environment variable, or asked for when
the script starts. It is sent in a request header, never put in a URL or a file.

Usage:
  pip install requests pyproj
  python mapillary_coverage.py                                   # demo tile 183000_579000
  python mapillary_coverage.py --bbox-rd 183000 579000 183500 579500
  python mapillary_coverage.py --samples 10
  python mapillary_coverage.py --proxy-auth    # in Claude Code cloud, token stored as a network secret
"""

import argparse
import collections
import datetime as dt
import getpass
import json
import math
import os
import sys
import time

import requests
from pyproj import Transformer

API = "https://graph.mapillary.com/images"
FIELDS = ("id,captured_at,compass_angle,computed_compass_angle,geometry,computed_geometry,"
          "camera_type,is_pano,camera_parameters,width,height,thumb_1024_url,sequence")
TO_WGS84 = Transformer.from_crs(28992, 4326, always_xy=True)
TO_RD = Transformer.from_crs(4326, 28992, always_xy=True)
SUMMER = {6, 7, 8}


def get_token(proxy_auth=False):
    if proxy_auth:  # a Claude Code cloud environment's network secret adds the header for us
        return None
    tok = os.environ.get("MAPILLARY_TOKEN", "").strip()
    if not tok:
        tok = getpass.getpass("Mapillary access token (MLY|...): ").strip()
    if not tok:
        sys.exit("No token given.")
    return tok


def fetch_box(session, token, rd_box, limit=2000, tries=4):
    """All images in one RD box (converted to a lon/lat bbox)."""
    x0, y0, x1, y1 = rd_box
    # RD is slightly rotated against lon/lat: take all 4 corners so the box covers the whole cell
    corners = [TO_WGS84.transform(x, y) for x, y in ((x0, y0), (x1, y0), (x0, y1), (x1, y1))]
    lon0, lat0 = min(c[0] for c in corners), min(c[1] for c in corners)
    lon1, lat1 = max(c[0] for c in corners), max(c[1] for c in corners)
    params ={"fields": FIELDS, "bbox": f"{lon0:.7f},{lat0:.7f},{lon1:.7f},{lat1:.7f}", "limit": limit}
    headers = {"Authorization": f"OAuth {token}"} if token else {}
    for attempt in range(tries):
        try:
            r = session.get(API, params=params, headers=headers, timeout=60)
        except requests.RequestException as e:
            if attempt == tries - 1:
                raise SystemExit(f"Network error talking to Mapillary: {e}")
            time.sleep(2 * (attempt + 1))
            continue
        if r.status_code in (401, 403):
            raise SystemExit("Mapillary refused the token (401/403). Check that it is a client access token (MLY|...).")
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(3 * (attempt + 1))
            continue
        r.raise_for_status()
        data = r.json().get("data", [])
        return data, len(data) >= limit
    raise SystemExit(f"Mapillary kept failing for box {rd_box}.")


def fetch_area(session, token, rd_box, cell=250.0):
    """Split the area into cells (the API caps results per request), split again if a cell is full."""
    x0, y0, x1, y1 = rd_box
    todo = []
    x = x0
    while x < x1:
        y = y0
        while y < y1:
            todo.append((x, y, min(x + cell, x1), min(y + cell, y1)))
            y += cell
        x += cell
    seen = {}
    done = 0
    while todo:
        box = todo.pop()
        data, full = fetch_box(session, token, box)
        if full and (box[2] - box[0]) > 30:
            mx, my = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            todo += [(box[0], box[1], mx, my), (mx, box[1], box[2], my),
                     (box[0], my, mx, box[3]), (mx, my, box[2], box[3])]
            continue
        for d in data:
            seen[d["id"]] = d
        done += 1
        print(f"  {done} boxes done, {len(seen)} images so far", end="\r", flush=True)
    print()
    return list(seen.values())


def describe(img):
    geom = img.get("computed_geometry") or img.get("geometry") or {}
    lon, lat = geom.get("coordinates", [None, None])[:2]
    if lon is None:
        return None
    x, y = TO_RD.transform(lon, lat)
    when = dt.datetime.fromtimestamp(img["captured_at"] / 1000, tz=dt.timezone.utc) if img.get("captured_at") else None
    heading = img.get("computed_compass_angle")
    sfm = heading is not None
    if heading is None:
        heading = img.get("compass_angle")
    pano = bool(img.get("is_pano")) or img.get("camera_type") in ("spherical", "equirectangular")
    return dict(id=img["id"], x=x, y=y, date=when.date().isoformat() if when else None,
                year=when.year if when else None, month=when.month if when else None,
                heading=round(heading, 1) if heading is not None else None, is_pano=pano,
                camera_type=img.get("camera_type"), has_sfm=sfm,
                has_camera_params=bool(img.get("camera_parameters")),
                width=img.get("width"), height=img.get("height"),
                sequence=img.get("sequence"), thumb=img.get("thumb_1024_url"))


def write_geojson(rows, path_points, path_views, view_len=25.0):
    crs = {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::28992"}}
    pts, views = [], []
    for r in rows:
        props = {k: v for k, v in r.items() if k not in ("x", "y", "thumb")}
        props["url"] = f"https://www.mapillary.com/app/?pKey={r['id']}"
        pts.append({"type": "Feature", "properties": props,
                    "geometry": {"type": "Point", "coordinates": [round(r["x"], 2), round(r["y"], 2)]}})
        if not r["is_pano"] and r["heading"] is not None:
            a = math.radians(r["heading"])
            x2, y2 = r["x"] + view_len * math.sin(a), r["y"] + view_len * math.cos(a)
            views.append({"type": "Feature", "properties": {"id": r["id"], "date": r["date"]},
                          "geometry": {"type": "LineString",
                                       "coordinates": [[round(r["x"], 2), round(r["y"], 2)], [round(x2, 2), round(y2, 2)]]}})
    json.dump({"type": "FeatureCollection", "crs": crs, "features": pts}, open(path_points, "w"))
    json.dump({"type": "FeatureCollection", "crs": crs, "features": views}, open(path_views, "w"))


def download_samples(session, rows, rd_box, n, folder="samples"):
    """A few recent summer photos (normal cameras first), spread over the area."""
    cx, cy = (rd_box[0] + rd_box[2]) / 2, (rd_box[1] + rd_box[3]) / 2
    pool = [r for r in rows if r["thumb"] and r["month"] in SUMMER] or [r for r in rows if r["thumb"]]
    pool.sort(key=lambda r: (r["is_pano"], -(r["year"] or 0), math.hypot(r["x"] - cx, r["y"] - cy)))
    picked, used_seq = [], set()
    for r in pool:  # at most one per sequence, so the samples are not all from one street
        if r["sequence"] in used_seq:
            continue
        picked.append(r)
        used_seq.add(r["sequence"])
        if len(picked) >= n:
            break
    os.makedirs(folder, exist_ok=True)
    for r in picked:
        try:
            img = session.get(r["thumb"], timeout=60)
            img.raise_for_status()
            name = f"{folder}/{r['date']}_{'pano' if r['is_pano'] else 'photo'}_{r['id']}.jpg"
            open(name, "wb").write(img.content)
            print(f"  saved {name}")
        except requests.RequestException as e:
            print(f"  could not download sample {r['id']}: {e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bbox-rd", nargs=4, type=float, default=[183000, 579000, 184000, 580000],
                    metavar=("XMIN", "YMIN", "XMAX", "YMAX"), help="area in RD New (default: tile 183000_579000)")
    ap.add_argument("--samples", type=int, default=6, help="summer photos to download (0 = none)")
    ap.add_argument("--proxy-auth", action="store_true",
                    help="send no token: a Claude Code cloud environment's network secret adds it")
    a = ap.parse_args()

    token = get_token(a.proxy_auth)
    session = requests.Session()
    box = tuple(a.bbox_rd)
    area_km2 = (box[2] - box[0]) * (box[3] - box[1]) / 1e6
    print(f"Asking Mapillary for images in RD {box} ({area_km2:.2f} km2)...")
    raw = fetch_area(session, token, box)
    rows = [r for r in (describe(i) for i in raw) if r]
    rows = [r for r in rows if box[0] <= r["x"] < box[2] and box[1] <= r["y"] < box[3]]
    if not rows:
        print("No Mapillary images in this area. The street layer is not an option here.")
        return

    n = len(rows)
    pano = sum(r["is_pano"] for r in rows)
    summer = [r for r in rows if r["month"] in SUMMER]
    years = collections.Counter(r["year"] for r in rows if r["year"])
    months = collections.Counter(r["month"] for r in rows if r["month"])
    sfm = sum(r["has_sfm"] for r in rows)
    cam = sum(r["has_camera_params"] for r in rows)
    seqs = len({r["sequence"] for r in rows})

    print(f"\nImages: {n} in {seqs} sequences ({n / area_km2:.0f} per km2)")
    print(f"  normal photos: {n - pano}   360 panoramas: {pano}")
    print(f"  with processed position/heading: {sfm} ({sfm / n:.0%})   with camera parameters: {cam} ({cam / n:.0%})")
    print(f"  from summer (Jun-Aug): {len(summer)} ({len(summer) / n:.0%})")
    print("  by year:  " + ", ".join(f"{y}: {c}" for y, c in sorted(years.items())))
    print("  by month: " + ", ".join(f"{dt.date(2000, m, 1):%b}: {c}" for m, c in sorted(months.items())))
    recent = sum(c for y, c in years.items() if y >= 2023)
    print(f"  from 2023 or later: {recent} ({recent / n:.0%})")

    write_geojson(rows, "mapillary_points.geojson", "mapillary_views.geojson")
    print("\nWrote mapillary_points.geojson and mapillary_views.geojson (RD New): drag them into QGIS.")
    if a.samples:
        print(f"Downloading {a.samples} sample photos:")
        download_samples(session, rows, box, a.samples)

    print("\nRough verdict:")
    if n - pano < 200:
        print("  Thin coverage: use street photos only as a small validation sample, or drop them.")
    elif len(summer) < 0.1 * n:
        print("  Good for checking window counts, but few summer photos: don't rely on them for awnings.")
    else:
        print("  Usable: enough photos for a validation sample, including summer ones for shading.")


if __name__ == "__main__":
    main()
