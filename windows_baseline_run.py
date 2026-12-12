"""windows_baseline_run.py - run the local (no-model) window check on every wall: windows_baseline.csv.
Only a fallback: it misses many windows. Use the Mistral or SAM 3 step for real numbers."""
import csv
import json
import os
import sys

import cv2

import windows_baseline as wb

d = sys.argv[1]
rows = list(csv.DictReader(open(os.path.join(d, "walls.csv"))))
out = []
for r in rows:
    im = cv2.cvtColor(cv2.imread(os.path.join(d, r["file"])), cv2.COLOR_BGR2RGB)
    v = cv2.imread(os.path.join(d, r["file"].replace(".jpg", "_vis.png")), 0)
    boxes, g, _ = wb.detect(im, v)
    H, W = v.shape
    out.append({**r, "n_windows": len(boxes), "glass_frac": None if g is None else round(g, 3),
                "glass_m2": None if g is None else round(g * float(r["area_m2"]), 2), "not_a_wall": False,
                "boxes": json.dumps([[round(x / W, 3), round(y / H, 3), round(w / W, 3), round(h / H, 3), "window"] for x, y, w, h in boxes]),
                "model": "baseline"})
with open(os.path.join(d, "windows_baseline.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
print(f"windows_baseline.csv: {len(out)} walls")
