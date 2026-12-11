"""make_ortho.py - 2026 RGB orthophoto of the block (20 cm/px JPEG) as the demo map's base.

  python make_ortho.py <demo dir> xmin ymin xmax ymax [cir index geojson]

The RGB tiles sit next to the CIR tiles listed in the hackathon index (same name, /rgb/)."""
import json
import os
import sys

import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling
from shapely.geometry import box, shape

out_dir = sys.argv[1]
bb = [float(v) for v in sys.argv[2:6]]
index = sys.argv[6] if len(sys.argv) > 6 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "ortho_cir_2026_leeuwarden.geojson")
X0, Y0, X1, Y1 = bb[0] - 10, bb[1] - 10, bb[2] + 10, bb[3] + 10
res = 0.2
W, H = int(round((X1 - X0) / res)), int(round((Y1 - Y0) / res))
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
img = np.zeros((H, W, 3), np.uint8)
for f in json.load(open(index))["features"]:
    g = shape(f["geometry"])
    if not g.intersects(box(X0, Y0, X1, Y1)):
        continue
    url = f["properties"]["file"].replace("/cir/", "/rgb/").replace("_CIR_", "_RGB_")
    with rasterio.open("/vsicurl/" + url if url.startswith("http") else url) as ds:
        l, b, r, t = ds.bounds
        ix0, iy0, ix1, iy1 = max(X0, l), max(Y0, b), min(X1, r), min(Y1, t)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        c0, c1 = int(round((ix0 - X0) / res)), int(round((ix1 - X0) / res))
        r0, r1 = int(round((Y1 - iy1) / res)), int(round((Y1 - iy0) / res))
        a = ds.read([1, 2, 3], window=ds.window(ix0, iy0, ix1, iy1), out_shape=(3, r1 - r0, c1 - c0), resampling=Resampling.average)
        img[r0:r1, c0:c1] = np.transpose(a, (1, 2, 0))
cv2.imwrite(os.path.join(out_dir, "ortho.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 78, cv2.IMWRITE_JPEG_PROGRESSIVE, 1])
print(f"ortho.jpg {W}x{H} px")
