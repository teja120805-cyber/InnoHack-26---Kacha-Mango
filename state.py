"""
state.py — the single shared state the sorting loop writes and the dashboard
reads. One module-level dict, one lock, and a handful of tiny accessors.

Everything goes through the lock so the Flask thread never reads a half-written
dict. snapshot() returns a plain, deep-ish copy safe to json.dumps (the deque
becomes a list). The latest annotated JPEG lives separately (set_frame /
get_frame) because it's bytes, not JSON.
"""
import copy
import threading
import time
from collections import deque

import config

_lock = threading.Lock()
_start = time.time()
_frame = None  # latest annotated frame as JPEG bytes, or None

_BINS = ["PLASTIC", "METAL", "ORGANIC", "REJECT"]

STATE = {
    "system": {
        "state": "INIT",
        "uptime_s": 0.0,
        "loop_fps": 0.0,
        "fault_count": 0,
        "last_fault": "",
        "sim_mode": config.SIM_MODE,
    },
    "current": {
        "image_id": None, "label": None, "confidence": 0.0, "margin": 0.0,
        "source": None, "reason": "", "contour_area": 0, "cv_probs": {},
    },
    "sensors": {"ir_present": False, "metal_flag": False},
    "servo": {"gate": "CLOSED", "chute": "REJECT", "moving": False},
    "counts": {b: 0 for b in _BINS + ["FAULT"]},   # classification outcomes
    "bins": {b: 0 for b in _BINS},                  # physical routings
    "recent": deque(maxlen=10),                     # newest first
    "control": {"bg_request": False},               # dashboard -> loop signals
}


def update(section, **kw):
    with _lock:
        STATE[section].update(kw)


def increment(section, key, by=1):
    with _lock:
        STATE[section][key] = STATE[section].get(key, 0) + by


def push_recent(item):
    """item: a small dict of primitives (safe to serialise)."""
    with _lock:
        STATE["recent"].appendleft(item)


def snapshot():
    """A deep-ish copy safe to json.dumps. Fills uptime at read time."""
    with _lock:
        snap = {
            "system": dict(STATE["system"]),
            "current": copy.deepcopy(STATE["current"]),
            "sensors": dict(STATE["sensors"]),
            "servo": dict(STATE["servo"]),
            "counts": dict(STATE["counts"]),
            "bins": dict(STATE["bins"]),
            "recent": list(STATE["recent"]),
        }
    snap["system"]["uptime_s"] = round(time.time() - _start, 1)
    return snap


def set_frame(jpeg_bytes):
    global _frame
    with _lock:
        _frame = jpeg_bytes


def get_frame():
    with _lock:
        return _frame


# ── dashboard -> loop control (Flask never touches the camera directly) ────
def request_background():
    with _lock:
        STATE["control"]["bg_request"] = True


def consume_bg_request():
    """Return True once if a background re-capture was requested, then clear."""
    with _lock:
        if STATE["control"]["bg_request"]:
            STATE["control"]["bg_request"] = False
            return True
        return False
