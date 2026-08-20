"""
vision.py — segmentation + handcrafted feature extraction + annotation.

This is the shared perception module used by training (offline) and by the
live loop later. Segmentation mirrors capture_dataset.py exactly so the model
sees the same masks the human tuned against.

All segmentation happens inside config.ROI. The returned mask is ROI-sized and
the returned contour is in ROI-LOCAL coordinates. extract_features re-crops the
ROI from the full frame, so callers just pass (frame, mask, contour) straight
through from segment().
"""
import math

import cv2
import numpy as np

import config

# Cached background so we don't hit disk every frame. Call load_background()
# (e.g. after the dashboard requests a re-capture) to refresh it.
_BACKGROUND = None


def load_background():
    """Load the empty-tray reference from disk into the module cache."""
    global _BACKGROUND
    if config.BACKGROUND_PATH.exists():
        _BACKGROUND = cv2.imread(str(config.BACKGROUND_PATH))
    else:
        _BACKGROUND = None
    return _BACKGROUND


def save_background(frame):
    """Persist a full frame as the new background reference and cache it."""
    global _BACKGROUND
    cv2.imwrite(str(config.BACKGROUND_PATH), frame)
    _BACKGROUND = frame.copy()
    return _BACKGROUND


def segment(frame):
    """absdiff vs background -> blur -> threshold -> open+close -> largest
    external contour. Returns (mask, contour, area) or (None, None, 0) when
    there's no background or no contour. mask/contour are ROI-local."""
    global _BACKGROUND
    if _BACKGROUND is None:
        load_background()
    if _BACKGROUND is None:
        return None, None, 0

    x, y, w, h = config.ROI
    roi = frame[y:y + h, x:x + w]
    bg = _BACKGROUND[y:y + h, x:x + w]
    diff = cv2.absdiff(roi, bg)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (config.BLUR_KERNEL, config.BLUR_KERNEL), 0)
    _, mask = cv2.threshold(gray, config.DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (config.MORPH_KERNEL, config.MORPH_KERNEL))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None, 0
    c = max(contours, key=cv2.contourArea)
    return mask, c, float(cv2.contourArea(c))


# Order MUST match the vector built in extract_features().
FEATURE_NAMES = [
    "h_mean", "s_mean", "v_mean", "h_std", "s_std", "v_std",  # colour
    "organic_hue_frac",                                        # colour
    "specular_frac", "max_local_contrast",                    # specular / gloss
    "area_norm", "aspect_ratio", "extent", "solidity", "circularity",  # shape
    "laplacian_var", "canny_density",                         # texture
]


def extract_features(frame, mask, contour):
    """Return a 1D float32 feature vector in FEATURE_NAMES order (16 features).

    Colour  : mean+std of H,S,V inside the mask; fraction of masked pixels in
              the organic (green/brown/yellow) hue band.
    Specular: fraction of bright+desaturated pixels (metal/gloss signature);
              max local contrast.
    Shape   : normalised area, aspect ratio, extent, solidity, circularity.
    Texture : Laplacian variance and Canny edge density inside the mask.
    """
    x, y, w, h = config.ROI
    roi = frame[y:y + h, x:x + w]
    m = mask > 0
    n = int(m.sum())
    if n == 0:                       # contour with no filled pixels — bail safe
        return np.zeros(len(FEATURE_NAMES), dtype=np.float32)

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0][m], hsv[..., 1][m], hsv[..., 2][m]

    # ── colour ──────────────────────────────────────────────────────────
    h_mean, s_mean, v_mean = H.mean(), S.mean(), V.mean()
    h_std, s_std, v_std = H.std(), S.std(), V.std()
    # OpenCV hue is 0-179. Yellow-green band ~[20,90]; brown ~ low hue, mid sat.
    organic = ((H >= 20) & (H <= 90)) | ((H <= 25) & (S > 50) & (V < 150))
    organic_hue_frac = float(organic.sum()) / n

    # ── specular / gloss ────────────────────────────────────────────────
    specular_frac = float(((V > 240) & (S < 40)).sum()) / n
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    kk = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    local_range = cv2.dilate(gray, kk).astype(np.int16) - cv2.erode(gray, kk).astype(np.int16)
    max_local_contrast = float(local_range[m].max()) / 255.0

    # ── shape ───────────────────────────────────────────────────────────
    area = float(cv2.contourArea(contour))
    bx, by, bw, bh = cv2.boundingRect(contour)
    aspect_ratio = bw / bh if bh else 0.0
    extent = area / (bw * bh) if bw * bh else 0.0
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    solidity = area / hull_area if hull_area else 0.0
    perim = cv2.arcLength(contour, True)
    circularity = 4.0 * math.pi * area / (perim * perim) if perim else 0.0
    area_norm = area / float(w * h)

    # ── texture ─────────────────────────────────────────────────────────
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    laplacian_var = float(lap[m].var())
    edges = cv2.Canny(gray, 50, 150)
    canny_density = float(((edges > 0) & m).sum()) / n

    return np.array([
        h_mean, s_mean, v_mean, h_std, s_std, v_std,
        organic_hue_frac,
        specular_frac, max_local_contrast,
        area_norm, aspect_ratio, extent, solidity, circularity,
        laplacian_var, canny_density,
    ], dtype=np.float32)


def annotate(frame, contour, label, conf):
    """Draw the contour + label/confidence onto a copy of the full frame.
    Used by the dashboard/event snapshots later. contour is ROI-local."""
    x, y, _, _ = config.ROI
    out = frame.copy()
    cv2.rectangle(out, (x, y), (x + config.ROI[2], y + config.ROI[3]), (0, 255, 255), 1)
    if contour is not None:
        cv2.drawContours(out, [contour + (x, y)], -1, (0, 255, 0), 2)
        bx, by, bw, bh = cv2.boundingRect(contour + (x, y))
        cv2.rectangle(out, (bx, by), (bx + bw, by + bh), (0, 255, 0), 1)
        text = f"{label} {conf:.2f}"
        cv2.putText(out, text, (bx, max(by - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return out
