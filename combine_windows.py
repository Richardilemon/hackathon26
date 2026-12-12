"""combine_windows.py - one answer per wall from the two Mistral prompts.
Count and window positions come from v3 (the boxes prompt: best at counting, and at leaving
blank walls blank). Glass share is the mean of two estimates: v3's box area, and v2's window
sizes in metres (measured against a ruler) scaled to v3's count. It is capped at 60 %, and
the two estimates are kept as a low/high range."""
import json
import sys

import numpy as np
import pandas as pd

d = sys.argv[1] if len(sys.argv) > 1 else "img/walls_block"
v3 = pd.read_csv(f"{d}/windows_v3.csv").set_index("file")
v2 = pd.read_csv(f"{d}/windows_v2.csv").set_index("file")
out = v3.copy()
g, lo, hi = [], [], []
boxes = []
for f, r in v3.iterrows():
    q = v2.loc[f]
    if r.not_a_wall or pd.isna(r.glass_frac):
        g.append(np.nan); lo.append(np.nan); hi.append(np.nan); boxes.append("[]"); continue
    if r.n_windows == 0:
        a = b2 = 0.0
    else:
        a = float(r.glass_frac)                                          # v3 box area
        b2 = min(0.9, r.n_windows * q.glass_frac / q.n_windows) if q.n_windows > 0 and not pd.isna(q.glass_frac) else a
    frac = min(0.6, (a + b2) / 2)
    g.append(round(frac, 3)); lo.append(round(min(a, b2), 3)); hi.append(round(min(0.9, max(a, b2)), 3))
    b = json.loads(r.boxes)
    glassy = sum(x[2] * x[3] for x in b if (x[4] if len(x) > 4 else "window") in ("window", "glass_door"))
    k = np.sqrt(frac / glassy) if glassy > 0 and frac > 0 else 1.0
    nb = []
    for x, y, w, h, *kind in b:                       # grow each box about its centre to the final glass area
        cx, cy = x + w / 2, y + h / 2
        w2, h2 = min(1, w * k), min(1, h * k)
        nb.append([round(float(np.clip(cx - w2 / 2, 0, 1 - w2)), 3), round(float(np.clip(cy - h2 / 2, 0, 1 - h2)), 3),
                   round(w2, 3), round(h2, 3), kind[0] if kind else "window"])
    boxes.append(json.dumps(nb))
out["glass_frac"] = g
out["glass_lo"], out["glass_hi"] = lo, hi
out["glass_m2"] = (out.glass_frac * out.area_m2).round(2)
out["boxes"] = boxes
out["n_windows_v2"] = v2.n_windows.reindex(out.index)
out["model"] = "mistralai/Mistral-Large-3-675B-Instruct-2512 (v3 count + v2 size)"
out.reset_index().to_csv(f"{d}/windows_mistral.csv", index=False)
ok = out[~out.not_a_wall.astype(bool)]
agree = (ok.n_windows - ok.n_windows_v2).abs() <= 1
print(f"{len(out)} walls; not a wall: {int(out.not_a_wall.astype(bool).sum())}; blank walls (0 windows): {(ok.n_windows == 0).mean():.0%}")
print(f"windows found: {int(ok.n_windows.sum())}; glass share median {ok.glass_frac.median():.2f}, on walls with windows {ok[ok.n_windows > 0].glass_frac.median():.2f}")
print(f"two prompts agree within 1 window on {agree.mean():.0%} of walls")
print(f"walls above 50% glass: {(ok.glass_frac > 0.5).mean():.0%}; median range between the two estimates: {(ok.glass_hi - ok.glass_lo).median():.2f}")
