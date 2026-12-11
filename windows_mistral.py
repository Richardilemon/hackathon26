"""
windows_mistral.py - count windows and measure glass on straightened walls with a Mistral
vision model on Nebul (EU-hosted, OpenAI-compatible API).

  export NEBUL_BASE_URL="https://<host from the organisers>/v1"
  export NEBUL_API_KEY="..."            # never hard-code it; never put it in a URL
  python windows_mistral.py --list-models
  python windows_mistral.py --walls img/walls_block --model <vision model id> --workers 6

Reads <walls>/walls.csv + the wall JPEGs/_vis.png masks, writes <walls>/windows_mistral.csv
(and a cache of raw answers so a rerun only sends walls it hasn't seen).
"""
import argparse
import base64
import concurrent.futures as cf
import csv
import json
import os
import re
import time

import cv2
import numpy as np
import requests

PROMPT_V3 = """You are looking at ONE building wall from a 2026 aerial oblique photo, straightened
so that it is seen head-on. Scale: {res_cm:.0f} cm per pixel, so the image is {w:.1f} m wide and
{h:.1f} m high. Areas painted black are hidden (trees, other buildings) - ignore them.

Find every window and glass door on the wall. Return ONLY a JSON object:
{{
 "windows": [{{"x": 0-1, "y": 0-1, "w": 0-1, "h": 0-1, "kind": "window|glass_door|solid_door|garage_door"}}],
 "glass_fraction": 0-1,      // glass area / visible wall area (frames count as glass opening)
 "floors": integer,          // storeys visible on this wall
 "shading": "none|screens|awning|shutters|balcony|trees",
 "material": "brick|render|panel|wood|glass|other",
 "confidence": 0-1
}}
x, y, w, h are fractions of the image width/height, (0, 0) = top-left.
Only list windows you can clearly see. Many side walls (gables) are blank: then "windows"
is an empty list and glass_fraction is 0. A window split by a mullion is ONE window.
If the image does not show a building wall (roof, ground, vegetation), return
{{"windows": [], "glass_fraction": null, "confidence": 0, "not_a_wall": true}}."""


PROMPT = """You are looking at ONE building wall from a 2026 aerial oblique photo, straightened
so that it is seen head-on. The wall is {w:.1f} m wide and {h:.1f} m high. Yellow ticks on
the left and bottom edges mark every metre. Areas painted black are hidden (trees, other
buildings): ignore them.

List every window and glass door you can see, floor by floor (floor 0 = ground floor).
Estimate each one's width and height in metres using the ticks; include the frame.
Return ONLY a JSON object:
{{
 "windows": [{{"floor": 0, "x": 0-1, "w_m": 1.2, "h_m": 1.4, "kind": "window|glass_door|solid_door|garage_door"}}],
 "floors": integer,
 "shading": "none|screens|awning|shutters|balcony|trees",
 "material": "brick|render|panel|wood|glass|other",
 "confidence": 0-1
}}
x = horizontal centre of the window as a fraction of the image width, 0 = left edge.
Count carefully: a window divided by a mullion into two panes is ONE window.
If the image does not show a building wall (roof, ground, vegetation), return
{{"windows": [], "confidence": 0, "not_a_wall": true}}."""


def add_ruler(im, w_m, h_m):
    """Yellow metre ticks on the left and bottom edges (longer every 5 m)."""
    H, W = im.shape[:2]
    px = W / max(w_m, 0.1)
    for i in range(int(w_m) + 1):
        L = 14 if i % 5 == 0 else 8
        x = min(W - 1, int(round(i * px)))
        cv2.line(im, (x, H - 1), (x, H - 1 - L), (0, 220, 255), 2)
    py = H / max(h_m, 0.1)
    for j in range(int(h_m) + 1):
        L = 14 if j % 5 == 0 else 8
        y = max(0, H - 1 - int(round(j * py)))
        cv2.line(im, (0, y), (L, y), (0, 220, 255), 2)
    return im


def session():
    s = requests.Session()
    s.headers["Authorization"] = "Bearer " + os.environ["NEBUL_API_KEY"]
    return s


def list_models(base):
    r = session().get(base.rstrip("/") + "/models", timeout=30)
    r.raise_for_status()
    for m in r.json().get("data", []):
        print(m.get("id"))


def encode(img_path, vis_path, max_side=1024, min_side=768, ruler=None):
    im = cv2.imread(img_path)
    v = cv2.imread(vis_path, 0)
    if v is not None:
        im[v == 0] = 0
    long = max(im.shape[:2])
    # walls are small (a 6 m wall is ~200 px): enlarge so the model's image patches see the frames
    sc = max_side / long if long > max_side else max(1.0, min(4.0, min_side / long))
    if sc != 1:
        im = cv2.resize(im, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
    if ruler:
        im = add_ruler(im, *ruler)
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return base64.b64encode(buf.tobytes()).decode(), v


def parse_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON in answer")
    return json.loads(m.group(0))


def ask(s, base, model, row, walls_dir, res, retries=3, version="v3"):
    b64, vis = encode(os.path.join(walls_dir, row["file"]), os.path.join(walls_dir, row["file"].replace(".jpg", "_vis.png")),
                      ruler=(float(row["width_m"]), float(row["height_m"])) if version == "v2" else None)
    prompt = PROMPT if version == "v2" else PROMPT_V3
    body = {
        "model": model,
        "temperature": 0,
        "max_tokens": 1200,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt.format(res_cm=res * 100, w=float(row["width_m"]), h=float(row["height_m"]))},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}},
        ]}],
    }
    for attempt in range(retries):
        try:
            r = s.post(base.rstrip("/") + "/chat/completions", json=body, timeout=120)
            if r.status_code == 400 and "response_format" in r.text and "response_format" in body:
                body.pop("response_format")          # some servers don't support JSON mode
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 + 4 * attempt)
                continue
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"]
            return text, parse_json(text)
        except (requests.RequestException, ValueError, KeyError) as e:
            err = e
            time.sleep(1 + 2 * attempt)
    raise RuntimeError(f"{row['file']}: {err}")


def summarise_v2(ans, row, vis_path):
    """Glass m2 = sum of window and glass-door sizes (m); glass share of the visible wall."""
    v = cv2.imread(vis_path, 0)
    vis_share = float((v > 0).mean()) if v is not None else 1.0
    area = float(row["area_m2"])
    W, H = float(row["width_m"]), float(row["height_m"])
    wins = [w for w in ans.get("windows", []) if isinstance(w, dict)]
    glassy = [w for w in wins if w.get("kind", "window") in ("window", "glass_door")]

    def f(x, d=0.0):
        try:
            return float(x)
        except (TypeError, ValueError):
            return d
    glass_m2 = sum(min(f(w.get("w_m")), W) * min(f(w.get("h_m")), H) for w in glassy)
    vis_m2 = max(area * vis_share, 0.5)
    gf = None if ans.get("not_a_wall") else float(np.clip(glass_m2 / vis_m2, 0, 0.9))
    floors = max(1, int(f(ans.get("floors"), 0)) or 1 + max([int(f(w.get("floor"))) for w in wins] or [0]))
    fh = H / floors
    boxes = []                       # schematic boxes from floor + centre + size (fractions of the wall)
    for w in wins:
        bw, bh = min(f(w.get("w_m")), W) / W, min(f(w.get("h_m")), H) / H
        x = float(np.clip(f(w.get("x"), 0.5) - bw / 2, 0, 1 - bw))
        fl = int(np.clip(f(w.get("floor")), 0, floors - 1))
        y = float(np.clip((H - (fl + 0.5) * fh) / H - bh / 2, 0, 1 - bh))
        if w.get("kind") in ("solid_door", "glass_door", "garage_door"):
            y = 1 - bh if fl == 0 else y
        boxes.append([round(x, 3), round(y, 3), round(bw, 3), round(bh, 3), w.get("kind", "window")])
    return dict(n_windows=len(glassy), glass_frac=None if gf is None else round(gf, 3),
                glass_m2=None if gf is None else round(gf * area, 2),
                shading=ans.get("shading", ""), material=ans.get("material", ""),
                floors_seen=ans.get("floors", ""), confidence=ans.get("confidence", ""),
                not_a_wall=bool(ans.get("not_a_wall", False)), boxes=json.dumps(boxes))


def summarise(ans, row, vis_path, version="v3"):
    if version == "v2":
        return summarise_v2(ans, row, vis_path)
    v = cv2.imread(vis_path, 0)
    vis_share = float((v > 0).mean()) if v is not None else 1.0
    wins = [w for w in ans.get("windows", []) if isinstance(w, dict)]
    glassy = [w for w in wins if w.get("kind", "window") in ("window", "glass_door")]

    def f(x):
        try:
            return float(np.clip(float(x), 0, 1))
        except (TypeError, ValueError):
            return 0.0
    box_frac = sum(f(w.get("w")) * f(w.get("h")) for w in glassy) / max(vis_share, 0.05)
    gf = None if ans.get("not_a_wall") else float(np.clip(box_frac, 0, 0.9))   # boxes, not the model's guess
    area = float(row["area_m2"])
    return dict(n_windows=len(glassy), glass_frac=None if gf is None else round(gf, 3),
                glass_m2=None if gf is None else round(gf * area, 2),
                model_glass_frac=ans.get("glass_fraction"),
                shading=ans.get("shading", ""), material=ans.get("material", ""),
                floors_seen=ans.get("floors", ""), confidence=ans.get("confidence", ""),
                not_a_wall=bool(ans.get("not_a_wall", False)),
                boxes=json.dumps([[round(f(w.get(k)), 3) for k in ("x", "y", "w", "h")] + [w.get("kind", "window")] for w in wins]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--walls", help="folder written by extract_walls.py")
    ap.add_argument("--base-url", default=os.environ.get("NEBUL_BASE_URL"))
    ap.add_argument("--model", default=os.environ.get("NEBUL_MODEL"))
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--res", type=float, default=0.03)
    ap.add_argument("--prompt", default="v3", choices=["v2", "v3"])
    a = ap.parse_args()
    if not a.base_url or "NEBUL_API_KEY" not in os.environ:
        raise SystemExit("set NEBUL_BASE_URL and NEBUL_API_KEY first")
    if a.list_models:
        return list_models(a.base_url)
    rows = list(csv.DictReader(open(os.path.join(a.walls, "walls.csv"))))[: a.limit]
    cache_path = os.path.join(a.walls, f"mistral_cache_{a.prompt}_{a.model.split('/')[-1]}.jsonl")
    cache = {}
    if os.path.exists(cache_path):
        for line in open(cache_path):
            j = json.loads(line)
            cache[j["file"]] = j
    todo = [r for r in rows if r["file"] not in cache]
    print(f"{len(rows)} walls, {len(todo)} to send to {a.model}")
    s, t0 = session(), time.time()
    with open(cache_path, "a") as cf_out, cf.ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(ask, s, a.base_url, a.model, r, a.walls, a.res, 3, a.prompt): r for r in todo}
        for i, f in enumerate(cf.as_completed(futs), 1):
            r = futs[f]
            try:
                text, ans = f.result()
                j = {"file": r["file"], "answer": ans, "raw": text}
                cache[r["file"]] = j
                cf_out.write(json.dumps(j) + "\n")
                cf_out.flush()
            except RuntimeError as e:
                print("  failed:", e)
            if i % 25 == 0:
                print(f"  {i}/{len(todo)}  {time.time() - t0:.0f}s")
    out = []
    for r in rows:
        if r["file"] in cache:
            out.append({**r, **summarise(cache[r["file"]]["answer"], r, os.path.join(a.walls, r["file"].replace(".jpg", "_vis.png")), a.prompt),
                        "model": a.model, "prompt": a.prompt})
    with open(os.path.join(a.walls, "windows_mistral.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"wrote windows_mistral.csv ({len(out)} walls)")


if __name__ == "__main__":
    main()
