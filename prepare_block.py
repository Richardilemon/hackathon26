"""
prepare_block.py - everything the wall step needs for one block:

  * 3DBAG buildings (LoD2.2 walls/roofs + LoD0 footprints) from the 3DBAG API
  * two surface models from the AHN6 point cloud: one with buildings only (what can hide a
    wall in the leaf-off March photos) and one with everything (for tree shade)
  * the smallest set of oblique photos that sees most wall area, downloaded
"""
import json
import os
import pickle

import numpy as np
import requests
from shapely.geometry import box, shape

import bag3d
import facade
import occlusion
from oblique_camera import load_cameras

OCCLUDERS = (2, 6, 9, 26)       # ground, building, water, structures (not class 1: trees, fences, cars)


def tiles_for(index_geojson, bbox):
    idx = json.load(open(index_geojson))
    return [f["properties"]["file"] for f in idx["features"] if shape(f["geometry"]).intersects(box(*bbox))]


def outer_walls(buildings, min_w=2.0, min_h=2.0):
    walls = []
    for bd in buildings:
        ground = [s["coords"] for s in bd["surfaces"] if s["type"] == "GroundSurface"]
        cen = np.vstack(ground).mean(0) if ground else None
        for k, s in enumerate(bd["surfaces"]):
            if s["type"] != "WallSurface" or not s["attrs"].get("on_footprint_edge", True):
                continue
            fr = facade.wall_frame(s["coords"], s["coords"].mean(0) - cen if cen is not None else None)
            if fr is None or fr["width"] < min_w or fr["height"] < min_h:
                continue
            walls.append((bd["id"], k, fr))
    return walls


def choose_photos(cams, walls, max_photos=10, min_gain=0.03, max_angle=60):
    """Greedy set cover: add the photo that adds the most (better-seen) wall area."""
    names = list(cams)
    C = np.array([[cams[n].X0, cams[n].Y0, cams[n].Z0] for n in names])
    cover = {}
    for wi, (_, _, fr) in enumerate(walls):
        c = np.array([fr["o"][0], fr["o"][1], fr["z"].mean()])
        c[:2] += fr["u"][:2] * (fr["s"].min() + fr["s"].max()) / 2
        for j in np.where(np.hypot(C[:, 0] - c[0], C[:, 1] - c[1]) < 2500)[0]:
            to = C[j] - c
            ang = np.degrees(np.arccos(np.clip(np.dot(to, fr["n"]) / np.linalg.norm(to), -1, 1)))
            if ang > max_angle:
                continue
            col, row, f = cams[names[j]].project(*c)
            if f and cams[names[j]].in_image(col, row, 250):
                cover.setdefault(names[j], {})[wi] = ang
    area = np.array([fr["width"] * fr["height"] for _, _, fr in walls])
    chosen, covered = [], {}
    while len(chosen) < max_photos and cover:
        gain = {n: sum(area[w] for w, a in d.items() if w not in covered or a < covered[w] - 15)
                for n, d in cover.items() if n not in chosen}
        if not gain:
            break
        n = max(gain, key=gain.get)
        if gain[n] < min_gain * area.sum():
            break
        chosen.append(n)
        for w, a in cover[n].items():
            covered[w] = min(a, covered.get(w, 999))
    share = area[list(covered)].sum() / area.sum() if covered else 0
    return chosen, share


def download(cams, names, img_dir):
    os.makedirs(img_dir, exist_ok=True)
    s = requests.Session()
    for n in names:
        path = os.path.join(img_dir, n + ".tif")
        if os.path.exists(path) and os.path.getsize(path) > 1e6:
            continue
        with s.get(cams[n].url, stream=True, timeout=600) as r:
            r.raise_for_status()
            with open(path + ".part", "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        os.replace(path + ".part", path)
        print(f"  downloaded {n}")


def prepare(bbox, work, oblique_gpkg, copc_index, img_dir, margin=60, max_photos=10, skip_download=False):
    os.makedirs(work, exist_ok=True)
    print("3DBAG: buildings, walls and footprints")
    b = bag3d.fetch(bbox)
    walls = outer_walls(b)
    pickle.dump(walls, open(os.path.join(work, "walls.pkl"), "wb"))
    fp = bag3d.footprints((bbox[0] - 20, bbox[1] - 20, bbox[2] + 20, bbox[3] + 20))
    fp = fp.drop(columns=[c for c in fp.columns if fp[c].map(lambda v: isinstance(v, (list, dict))).any()])
    fp.to_file(os.path.join(work, "pand.gpkg"), layer="pand", driver="GPKG")
    print(f"  {len(b)} buildings, {len(walls)} outer walls, {len(fp)} footprints")

    big = (bbox[0] - margin, bbox[1] - margin, bbox[2] + margin, bbox[3] + margin)
    urls = tiles_for(copc_index, big)
    print(f"AHN6: surface models from {len(urls)} point-cloud tiles")
    occ = occlusion.SurfaceModel(urls, big, keep_classes=OCCLUDERS)
    pickle.dump(occ, open(os.path.join(work, "dsm_occluders.pkl"), "wb"))
    full = occlusion.SurfaceModel(urls, big)
    pickle.dump(full, open(os.path.join(work, "dsm_all.pkl"), "wb"))

    cams = load_cameras(oblique_gpkg)
    names, share = choose_photos(cams, walls, max_photos)
    open(os.path.join(work, "photos.txt"), "w").write("\n".join(names))
    print(f"Oblique: {len(names)} photos see {share:.0%} of the wall area")
    if not skip_download:
        download(cams, names, img_dir)
    return names
