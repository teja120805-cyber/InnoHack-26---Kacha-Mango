"""
logger.py — one CSV row + one annotated snapshot per sorting event.

data/events.csv is the audit trail; data/events/<image_id>.jpg is the demo
material AND future training data. Everything here is best-effort: a logging
failure must never take down the sorting loop, so callers wrap accordingly and
we keep the writes simple and self-healing (header written on first row).
"""
import csv
import os

import cv2

import config

COLUMNS = [
    "timestamp", "image_id", "label", "confidence", "margin", "source", "reason",
    "metal_flag", "cv_plastic", "cv_metal", "cv_organic", "contour_area", "sort_success",
]


def log_event(timestamp, image_id, result, metal_flag, cv_probs, contour_area,
              sort_success, annotated_frame=None):
    """Append one event row and (if given) save its annotated snapshot."""
    row = {
        "timestamp": timestamp,
        "image_id": image_id,
        "label": result.label,
        "confidence": round(result.confidence, 4),
        "margin": round(result.margin, 4),
        "source": result.source,
        "reason": result.reason,
        "metal_flag": int(bool(metal_flag)),
        "cv_plastic": round(cv_probs.get("plastic", 0.0), 4),
        "cv_metal": round(cv_probs.get("metal", 0.0), 4),
        "cv_organic": round(cv_probs.get("organic", 0.0), 4),
        "contour_area": int(contour_area),
        "sort_success": int(bool(sort_success)),
    }
    new_file = not config.EVENT_LOG_CSV.exists()
    with open(config.EVENT_LOG_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            w.writeheader()
        w.writerow(row)

    if annotated_frame is not None:
        cv2.imwrite(str(config.EVENTS_DIR / f"{image_id}.jpg"), annotated_frame)


def read_events(n=50):
    """Return the last n events (newest first) as a list of dicts, for the
    dashboard. Returns [] if the file doesn't exist yet."""
    if not config.EVENT_LOG_CSV.exists():
        return []
    with open(config.EVENT_LOG_CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    return rows[-n:][::-1]
