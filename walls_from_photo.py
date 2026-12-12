"""
walls_from_photo.py - straighten every 3DBAG wall that one oblique photo sees well.

  python walls_from_photo.py --gpkg obliek_hackathon2026.gpkg \
      --photo 2026_03_19_02_A_22052105223_L_hrl --image L.tif \
      --bbox 184350 578350 184600 578600 --out walls/

Writes one JPEG per wall (3 cm per pixel by default, seen head-on) and walls.csv with
building id, wall index, width, height, view angle and the file name.
The oblique photos are hackathon-only: keep the output out of public repos and delete it
after the event.
"""
import argparse
import csv
import os

import cv2
import numpy as np

import bag3d
import facade
from oblique_camera import load_cameras


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpkg", required=True)
    ap.add_argument("--photo", required=True, help="BESTANDSNAAM of the photo")
    ap.add_argument("--image", required=True, help="local copy of that photo (TIFF)")
    ap.add_argument("--bbox", nargs=4, type=float, required=True, metavar=("XMIN", "YMIN", "XMAX", "YMAX"))
    ap.add_argument("--out", default="walls")
    ap.add_argument("--res", type=float, default=0.03, help="metres per output pixel")
    ap.add_argument("--max-angle", type=float, default=55, help="max angle between wall normal and camera ray")
    ap.add_argument("--min-width", type=float, default=4)
    ap.add_argument("--min-height", type=float, default=2.5)
    a = ap.parse_args()

    cam = load_cameras(a.gpkg)[a.photo]
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for bd in bag3d.fetch(a.bbox):
        ground = [s["coords"] for s in bd["surfaces"] if s["type"] == "GroundSurface"]
        centre = np.vstack(ground).mean(0) if ground else None
        for k, s in enumerate(bd["surfaces"]):
            if s["type"] != "WallSurface" or not s["attrs"].get("on_footprint_edge", True):
                continue
            hint = s["coords"].mean(0) - centre if centre is not None else None
            fr = facade.wall_frame(s["coords"], hint)
            if fr is None or fr["width"] < a.min_width or fr["height"] < a.min_height:
                continue
            ang, c = facade.view_angle(cam, fr)
            col, row, front = cam.project(*c)
            if ang > a.max_angle or not front or not cam.in_image(col, row, 200):
                continue
            img, mask = facade.straighten(cam, a.image, fr, res=a.res)
            if img is None:
                continue
            img[mask == 0] = (img[mask == 0] * 0.3).astype(np.uint8)
            name = f"{bd['id'].split('.')[-1]}_{k}.jpg"
            cv2.imwrite(os.path.join(a.out, name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
            rows.append(dict(building=bd["id"], wall=k, width_m=round(fr["width"], 2), height_m=round(fr["height"], 2),
                             view_angle_deg=round(ang, 1), facing_deg=round(float(np.degrees(np.arctan2(fr["n"][0], fr["n"][1]))) % 360, 1),
                             file=name))
    with open(os.path.join(a.out, "walls.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["building"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} walls written to {a.out}")


if __name__ == "__main__":
    main()
