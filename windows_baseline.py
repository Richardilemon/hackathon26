"""
windows_baseline.py - quick local window finder for straightened walls (no model, no network).

Two cues, chosen per wall:
  * light frames on a darker wall (typical Dutch brick + white frames): the panes are the holes
    inside the light frame pattern;
  * dark panes on a light (rendered/white) wall: the panes are dark rectangles.
Kept blobs must be window-sized and roughly rectangular. This is a fallback/cross-check only;
the main detector is the Mistral vision step (windows_mistral.py).
"""
import cv2
import numpy as np


def _rect_blobs(mask, res, min_w, min_h, max_w, max_h, min_fill, H):
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 4)
    out = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if not (min_w / res <= w <= max_w / res and min_h / res <= h <= max_h / res):
            continue
        if a / float(w * h) < min_fill or y + h >= H - 2:
            continue
        out.append((int(x), int(y), int(w), int(h), int(a)))
    return out


def detect(img_rgb, vis_mask, res=0.03, min_w=0.25, min_h=0.3, max_w=5.0, max_h=3.0, min_fill=0.6):
    """Returns (boxes [(x, y, w, h) px], glazing_frac of the visible wall, visible_m2)."""
    vis = vis_mask > 0
    n_vis = int(vis.sum())
    H = img_rgb.shape[0]
    if n_vis < 200:
        return [], None, 0.0
    lab = cv2.cvtColor(cv2.GaussianBlur(img_rgb, (3, 3), 0), cv2.COLOR_RGB2LAB)
    L = lab[:, :, 0].astype(np.int16)
    chroma = np.hypot(lab[:, :, 1].astype(np.int16) - 128, lab[:, :, 2].astype(np.int16) - 128)
    wall_L = int(np.median(L[vis]))
    k = max(3, int(0.06 / res)) | 1
    boxes = []
    if wall_L < 170:
        # light frames: clearly lighter than the wall and not very colourful
        frame = ((L > wall_L + 35) & (chroma < 25) & vis).astype(np.uint8) * 255
        frame = cv2.morphologyEx(frame, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        cnts, hier = cv2.findContours(frame, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        holes = np.zeros_like(frame)
        if hier is not None:
            for i, h in enumerate(hier[0]):
                if h[3] >= 0:                      # a hole inside a frame component
                    cv2.drawContours(holes, cnts, i, 255, -1)
        holes &= vis.astype(np.uint8) * 255
        # merge panes of one window (mullions) and add the frame around them
        mk = max(3, int(0.15 / res)) | 1
        win = cv2.morphologyEx(holes, cv2.MORPH_CLOSE, np.ones((mk, mk), np.uint8))
        win = cv2.dilate(win, np.ones((k, k), np.uint8))
        boxes = _rect_blobs(win, res, min_w, min_h, max_w, max_h, min_fill * 0.85, H)
    if not boxes:
        # dark panes on a lighter wall
        dark = ((L < wall_L - 40) & vis).astype(np.uint8) * 255
        dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
        mk = max(3, int(0.12 / res)) | 1
        dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((mk, mk), np.uint8))
        boxes = _rect_blobs(dark, res, min_w, min_h, max_w, max_h, min_fill, H)
    glass = sum(w * h for _, _, w, h, _ in boxes)
    return [b[:4] for b in boxes], min(0.9, glass / n_vis), n_vis * res * res
