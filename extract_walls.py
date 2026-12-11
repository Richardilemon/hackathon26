"""
extract_walls.py - for every outer 3DBAG wall in a block, pick the oblique photo with the
clearest, most head-on view (occlusion-checked against the AHN6 surface model) and save the
wall straightened at 3 cm/px, plus a mask of the parts that are actually visible.

Output: <out>/walls.csv and <out>/<building>_<wall>.jpg / _vis.png
(hackathon-only imagery: keep out of public repos, delete after the event)
"""
import argparse
import csv
import os
import pickle
import sys
import time

import cv2
import numpy as np
import rasterio
from rasterio.windows import Window

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oblique_camera import load_cameras  # noqa: E402
import occlusion  # noqa: E402


def read_window(ds, c_lo, r_lo, w, h):
    """Read an RGB window, padding with black outside the image. rasterio's boundless=True
    silently returns all zeros on some of these JPEG/YCbCr TIFFs, so pad by hand."""
    out = np.zeros((3, h, w), np.uint8)
    c0, r0 = max(0, c_lo), max(0, r_lo)
    c1, r1 = min(ds.width, c_lo + w), min(ds.height, r_lo + h)
    if c1 > c0 and r1 > r0:
        out[:, r0 - r_lo:r1 - r_lo, c0 - c_lo:c1 - c_lo] = ds.read([1, 2, 3], window=Window(c0, r0, c1 - c0, r1 - r0))
    return out


def straighten_ds(cam, ds, frame, res):
    s0, s1 = frame["s"].min(), frame["s"].max()
    z0, z1 = frame["z"].min(), frame["z"].max()
    W = max(1, min(3000, int(round((s1 - s0) / res))))
    H = max(1, min(3000, int(round((z1 - z0) / res))))
    ii, jj = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    S = s0 + ii * (s1 - s0) / W
    Z = z1 - jj * (z1 - z0) / H
    col, row, front = cam.project(frame["o"][0] + S * frame["u"][0], frame["o"][1] + S * frame["u"][1], Z)
    c_lo, c_hi = int(np.floor(col.min())) - 2, int(np.ceil(col.max())) + 2
    r_lo, r_hi = int(np.floor(row.min())) - 2, int(np.ceil(row.max())) + 2
    src = read_window(ds, c_lo, r_lo, c_hi - c_lo, r_hi - r_lo)
    src = np.ascontiguousarray(np.transpose(src, (1, 2, 0)))
    img = cv2.remap(src, (col - c_lo).astype(np.float32), (row - r_lo).astype(np.float32), cv2.INTER_LINEAR)
    poly = np.stack([(frame["s"] - s0) / (s1 - s0) * W, (z1 - frame["z"]) / (z1 - z0) * H], 1)
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 255)
    return img, mask


def vis_grid(sm, cam, frame, step=0.5):
    """Visibility on a regular (s, z) grid over the wall's bounding box (rows top->bottom)."""
    s0, s1 = frame["s"].min(), frame["s"].max()
    z0, z1 = frame["z"].min(), frame["z"].max()
    ns, nz = max(2, int(np.ceil((s1 - s0) / step))), max(2, int(np.ceil((z1 - z0) / step)))
    S, Z = np.meshgrid(s0 + (np.arange(ns) + 0.5) * (s1 - s0) / ns, z1 - (np.arange(nz) + 0.5) * (z1 - z0) / nz)
    P = np.stack([frame["o"][0] + S.ravel() * frame["u"][0], frame["o"][1] + S.ravel() * frame["u"][1], Z.ravel()], 1)
    return sm.visible(P, (cam.X0, cam.Y0, cam.Z0), frame["n"]).reshape(nz, ns)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpkg", required=True)
    ap.add_argument("--walls", required=True, help="pickle of (building_id, wall_index, frame)")
    ap.add_argument("--dsm", required=True, help="pickled occlusion.SurfaceModel")
    ap.add_argument("--photos", required=True, help="text file with photo names; images in --img-dir")
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=float, default=0.03)
    ap.add_argument("--max-angle", type=float, default=60)
    ap.add_argument("--min-visible", type=float, default=0.4)
    a = ap.parse_args()

    cams = load_cameras(a.gpkg)
    names = open(a.photos).read().split()
    walls = pickle.load(open(a.walls, "rb"))
    sm = pickle.load(open(a.dsm, "rb"))
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    # 1. score every (wall, photo) pair: share of the wall visible x cos(view angle)
    best = {}
    for wi, (bid, k, fr) in enumerate(walls):
        c = np.array([fr["o"][0], fr["o"][1], fr["z"].mean()])
        c[:2] += fr["u"][:2] * (fr["s"].min() + fr["s"].max()) / 2
        P, _ = occlusion.wall_samples(fr, spacing=1.0)
        if len(P) == 0:
            continue
        for n in names:
            cam = cams[n]
            to = np.array([cam.X0, cam.Y0, cam.Z0]) - c
            ang = float(np.degrees(np.arccos(np.clip(np.dot(to, fr["n"]) / np.linalg.norm(to), -1, 1))))
            if ang > a.max_angle:
                continue
            col, row, f = cam.project(*P.T)
            if not f.all() or not np.all([cam.in_image(cc, rr, 20) for cc, rr in zip(col, row)]):
                continue
            vis = float(sm.visible(P, (cam.X0, cam.Y0, cam.Z0), fr["n"]).mean())
            score = vis * np.cos(np.radians(ang))
            if vis >= a.min_visible and (wi not in best or score > best[wi][0]):
                best[wi] = (score, n, ang, vis)
    print(f"{len(best)}/{len(walls)} walls have a usable view ({time.time() - t0:.0f}s)")

    # 2. straighten, photo by photo
    rows = []
    for n in names:
        todo = [(wi, v) for wi, v in best.items() if v[1] == n]
        if not todo:
            continue
        cam = cams[n]
        with rasterio.open(os.path.join(a.img_dir, n + ".tif")) as ds:
            for wi, (score, _, ang, vis) in todo:
                bid, k, fr = walls[wi]
                img, mask = straighten_ds(cam, ds, fr, a.res)
                vg = vis_grid(sm, cam, fr)
                vmask = cv2.resize(vg.astype(np.uint8) * 255, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST)
                vmask = cv2.bitwise_and(vmask, mask)
                stem = f"{bid.split('.')[-1]}_{k}"
                cv2.imwrite(os.path.join(a.out, stem + ".jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
                cv2.imwrite(os.path.join(a.out, stem + "_vis.png"), vmask)
                rows.append(dict(building=bid, wall=k, width_m=round(fr["width"], 2), height_m=round(fr["height"], 2),
                                 area_m2=round(float(mask.mean() / 255 * fr["width"] * fr["height"]), 1),
                                 facing_deg=round(float(np.degrees(np.arctan2(fr["n"][0], fr["n"][1]))) % 360, 1),
                                 z_min=round(float(fr["z"].min()), 2), z_max=round(float(fr["z"].max()), 2),
                                 photo=n, view_angle_deg=round(ang, 1), visible_frac=round(vis, 2), file=stem + ".jpg"))
        print(f"  {n}: {len(todo)} walls ({time.time() - t0:.0f}s)")
    with open(os.path.join(a.out, "walls.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"done: {len(rows)} walls in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
