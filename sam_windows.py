"""
sam_windows.py - outline windows on the straightened walls with Meta's Segment Anything.

Two ways to run it:

  SAM 3, text prompt (best; needs a GPU and sam3.pt from huggingface.co/facebook/sam3,
  after accepting the SAM License there):
    python sam_windows.py --walls walls_block --backend sam3 --weights sam3.pt

  SAM 2.1 with Mistral's boxes as prompts ("Mistral finds, SAM outlines"; runs on CPU,
  weights download automatically from the Ultralytics GitHub releases):
    python sam_windows.py --walls walls_block --backend sam2 --weights sam2.1_b.pt \
        --boxes-from walls_block/windows_v3.csv

Writes <walls>/windows_sam_<backend>.csv (same columns as windows_mistral.csv, so
heat_passport.py can use it) and <walls>/sam_<backend>/<wall>_mask.png for checking.
Glass = union of the window masks inside the visible part of the wall, at 3 cm/px.
Oblique imagery is hackathon-only: keep the walls folder and masks out of public repos.
"""
import argparse
import csv
import json
import os
import time

import cv2
import numpy as np


def keep_window_masks(masks, scores, vis, res, min_m2=0.12, max_m2=9.0, min_fill=0.55, max_overlap=0.5):
    """Drop masks that are not window-like: wrong size, not rectangular, mostly hidden, or duplicates."""
    H, W = vis.shape
    kept, union = [], np.zeros((H, W), bool)
    order = np.argsort(-np.asarray(scores)) if len(scores) else []
    for i in order:
        m = masks[i]
        if m.shape != (H, W):
            m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        a = int(m.sum())
        if a == 0:
            continue
        area_m2 = a * res * res
        if not (min_m2 <= area_m2 <= max_m2):
            continue
        ys, xs = np.nonzero(m)
        bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        if a / float(bw * bh) < min_fill:                  # windows are rectangles
            continue
        if bw > 0.9 * W or bh > 0.9 * H:                    # the whole wall, not a window
            continue
        if (m & vis).sum() < 0.6 * a:                       # mostly in a hidden part
            continue
        if (m & union).sum() > max_overlap * a:             # duplicate of a kept mask
            continue
        kept.append((m, (xs.min(), ys.min(), bw, bh), float(scores[i])))
        union |= m
    return kept, union


def run_sam3(predictor, img_rgb, text, boxes_px=None):
    predictor.set_image(img_rgb[:, :, ::-1].copy())          # Ultralytics expects BGR arrays
    kw = {"text": [text]}
    if boxes_px:
        kw["bboxes"] = boxes_px
    res = predictor(**kw)
    r = res[0] if isinstance(res, (list, tuple)) else res
    if r.masks is None:
        return [], []
    return r.masks.data.cpu().numpy().astype(bool), r.boxes.conf.cpu().numpy()


def run_sam2(model, img_rgb, boxes_px):
    if not boxes_px:
        return [], []
    res = model(img_rgb[:, :, ::-1].copy(), bboxes=boxes_px, verbose=False)
    r = res[0]
    if r.masks is None:
        return [], []
    conf = r.boxes.conf.cpu().numpy() if r.boxes is not None and r.boxes.conf is not None else np.ones(len(r.masks))
    return r.masks.data.cpu().numpy().astype(bool), conf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--walls", required=True, help="folder written by extract_walls.py")
    ap.add_argument("--backend", choices=["sam3", "sam2"], default="sam3")
    ap.add_argument("--weights", default=None, help="sam3.pt or sam2.1_b.pt")
    ap.add_argument("--boxes-from", help="windows_v3.csv: Mistral boxes as prompts (needed for sam2)")
    ap.add_argument("--text", default="window")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--res", type=float, default=0.03)
    ap.add_argument("--upscale", type=float, default=3.0, help="enlarge walls before SAM (they are small)")
    ap.add_argument("--imgsz", type=int, default=1008, help="SAM 3 input size, a multiple of 14 (1008 = its native size)")
    ap.add_argument("--files", nargs="*", help="only these wall files (for a test)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--sample", type=int, help="test on N random house-size walls (area > 12 m2, mostly visible)")
    a = ap.parse_args()

    rows = list(csv.DictReader(open(os.path.join(a.walls, "walls.csv"))))
    if a.files:
        rows = [r for r in rows if r["file"] in set(a.files)]
    if a.sample:
        import random
        pool = [r for r in rows if float(r["area_m2"]) > 12 and float(r["visible_frac"]) > 0.6]
        rows = random.Random(1).sample(pool, min(a.sample, len(pool)))
    rows = rows[: a.limit]
    prompts = {}
    if a.boxes_from:
        for r in csv.DictReader(open(a.boxes_from)):
            prompts[r["file"]] = [b for b in json.loads(r["boxes"]) if (b[4] if len(b) > 4 else "window") in ("window", "glass_door")]
    if a.backend == "sam2" and not prompts:
        raise SystemExit("sam2 needs --boxes-from (it has no idea what a window is on its own)")

    if a.backend == "sam3":
        import torch
        from ultralytics.models.sam import SAM3SemanticPredictor
        predictor = SAM3SemanticPredictor(overrides=dict(conf=a.conf, task="segment", mode="predict",
                                                         model=a.weights or "sam3.pt", save=False, verbose=False,
                                                         half=torch.cuda.is_available(), imgsz=a.imgsz))
    else:
        from ultralytics import SAM
        model = SAM(a.weights or "sam2.1_b.pt")

    mdir = os.path.join(a.walls, f"sam_{a.backend}")
    os.makedirs(mdir, exist_ok=True)
    out, t0 = [], time.time()
    for i, r in enumerate(rows, 1):
        img = cv2.cvtColor(cv2.imread(os.path.join(a.walls, r["file"])), cv2.COLOR_BGR2RGB)
        vis = cv2.imread(os.path.join(a.walls, r["file"].replace(".jpg", "_vis.png")), 0) > 0
        H, W = vis.shape
        k = a.upscale
        big = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC) if k != 1 else img
        bx = [[x * W * k, y * H * k, (x + w) * W * k, (y + h) * H * k] for x, y, w, h, *_ in prompts.get(r["file"], [])]
        if a.backend == "sam3":
            masks, scores = run_sam3(predictor, big, a.text)
        else:
            masks, scores = run_sam2(model, big, bx)
        kept, union = keep_window_masks(masks, scores, vis, a.res)
        n_vis = int(vis.sum())
        gf = float((union & vis).sum() / n_vis) if n_vis else None
        area = float(r["area_m2"])
        cv2.imwrite(os.path.join(mdir, r["file"].replace(".jpg", "_mask.png")), union.astype(np.uint8) * 255)
        out.append({**r, "n_windows": len(kept), "glass_frac": None if gf is None else round(gf, 3),
                    "glass_m2": None if gf is None else round(gf * area, 2), "not_a_wall": False,
                    "boxes": json.dumps([[round(x / W, 3), round(y / H, 3), round(w / W, 3), round(h / H, 3), "window"]
                                         for _, (x, y, w, h), _ in kept]),
                    "model": f"{a.backend}:{os.path.basename(a.weights or '')}" + ("+mistral-boxes" if bx else "")})
        if i % 10 == 0:
            print(f"  {i}/{len(rows)}  {time.time() - t0:.0f}s", flush=True)
    path = os.path.join(a.walls, f"windows_sam_{a.backend}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"wrote {path} ({len(out)} walls, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
