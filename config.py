"""
Single source of truth for every constant in the project.
No magic numbers anywhere else — if you find yourself typing a number in
another file, it probably belongs here instead.

Today (Day 1) we run on a laptop with no hardware, so SIM_MODE and
MOCK_HARDWARE are both True. Day 2 on the Pi we flip these (and fill in the
TODO hardware section at the bottom).
"""
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────
# Run mode
# ─────────────────────────────────────────────────────────────────────────
SIM_MODE = True        # True = no real camera loop expected by main.py
MOCK_HARDWARE = True   # True = mock sensors/servos, never import gpiozero/PCA9685

# ─────────────────────────────────────────────────────────────────────────
# Camera
# ─────────────────────────────────────────────────────────────────────────
CAMERA_INDEX = 0
FRAME_W = 640
FRAME_H = 480
TARGET_FPS = 30
WARMUP_FRAMES = 5      # frames to discard after any pause (exposure settle)

# v4l2-ctl controls we try to apply on startup to lock exposure + white
# balance (Linux/Pi only). Names differ across kernels and webcams, so we
# attempt every candidate independently and warn on the ones that fail.
V4L2_DEVICE = f"/dev/video{CAMERA_INDEX}"
V4L2_CONTROLS = [
    ("auto_exposure", 1),                  # newer kernels: 1 = manual
    ("exposure_auto", 1),                  # older UVC: 1 = manual mode
    ("exposure_time_absolute", 150),       # newer name
    ("exposure_absolute", 150),            # older name
    ("white_balance_automatic", 0),        # newer name
    ("white_balance_temperature_auto", 0), # older name
    ("white_balance_temperature", 4600),
]

# ─────────────────────────────────────────────────────────────────────────
# Region of interest — the inspection tray inside the 640x480 frame.
# (x, y, w, h). Tune this against the live preview until the tray fills it.
# ─────────────────────────────────────────────────────────────────────────
ROI = (120, 60, 400, 360)

# ─────────────────────────────────────────────────────────────────────────
# Segmentation (shared by capture_dataset.py today and vision.py later)
# ─────────────────────────────────────────────────────────────────────────
BLUR_KERNEL = 5        # Gaussian blur on the diff before threshold (odd)
DIFF_THRESHOLD = 25    # abs-diff intensity that counts as "object"
MORPH_KERNEL = 5       # structuring element size for open+close

# Contour area gate (pixels, measured inside the ROI). A frame whose largest
# contour is outside this band is rejected — too small = noise, too big =
# lighting/background drift. Tune both against the preview.
MIN_CONTOUR_AREA = 1500
MAX_CONTOUR_AREA = 120000

# ─────────────────────────────────────────────────────────────────────────
# Classes  (physical bins add a 4th, REJECT, handled in the decision layer)
# ─────────────────────────────────────────────────────────────────────────
CLASSES = ["plastic", "metal", "organic"]

# ─────────────────────────────────────────────────────────────────────────
# Fusion thresholds (used by decision.py — Phase 3)
# ─────────────────────────────────────────────────────────────────────────
CONF_HIGH = 0.70
MARGIN_HIGH = 0.25
CONF_LOW = 0.55
MARGIN_LOW = 0.15

# ─────────────────────────────────────────────────────────────────────────
# Paths — everything relative to the repo root, created on import.
# data/ and models/ are gitignored.
# ─────────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"               # capture_dataset.py writes here
EVENTS_DIR = DATA_DIR / "events"         # annotated event snapshots (Phase 4)
MANIFEST_CSV = DATA_DIR / "manifest.csv"
BACKGROUND_PATH = DATA_DIR / "background.jpg"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "classifier.joblib"
EVENT_LOG_CSV = DATA_DIR / "events.csv"

for _d in (DATA_DIR, RAW_DIR, EVENTS_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────
# HARDWARE (arrives Day 2) — TODO placeholders. NOT used in SIM_MODE.
# Fill these in once wiring is final; leave as-is today.
# ─────────────────────────────────────────────────────────────────────────
# gpiozero pins, BCM numbering:
PIN_IR_ENTRY = None    # TODO: FC-51 IR at the inspection tray
PIN_IR_EXIT = None     # TODO: FC-51 IR after the gate (VERIFY step)
PIN_METAL = None       # TODO: LJ12A3-4-Z/BX inductive sensor (NPN NO)

# PCA9685 channels:
SERVO_GATE_CHANNEL = None    # TODO
SERVO_CHUTE_CHANNEL = None   # TODO

# Servo angles in degrees — TODO calibrate on the real mechanism:
GATE_CLOSED_ANGLE = None     # TODO
GATE_OPEN_ANGLE = None       # TODO
CHUTE_ANGLES = {             # TODO: one preset angle per bin
    "PLASTIC": None,
    "METAL": None,
    "ORGANIC": None,
    "REJECT": None,
}

# ─────────────────────────────────────────────────────────────────────────
# Phase 4 — software timing & control (used by mock AND real backends).
# These are software-side constants, safe to set now. Servo ANGLES above stay
# TODO until we can calibrate on the mechanism.
# ─────────────────────────────────────────────────────────────────────────

# Physical bin order around the chute — used to compute travel distance so the
# settle dwell can scale with how far the chute rotates.
CHUTE_ORDER = ["PLASTIC", "METAL", "ORGANIC", "REJECT"]

# Servo motion timing (seconds).
GATE_MOVE_S = 0.4            # gate servo travel time
CHUTE_SETTLE_BASE_S = 0.30   # base dwell after any chute move
CHUTE_SETTLE_PER_BIN_S = 0.15  # extra dwell per bin of travel (scales w/ distance)
GATE_OPEN_DWELL_S = 0.80     # how long the trapdoor stays open to drop the object
GATE_RECOVER_S = 0.30        # settle after closing before detach

# Sensor debounce (seconds) — gpiozero Button bounce_time on the real backend.
SENSOR_DEBOUNCE_S = 0.05

# State-machine timeouts (seconds). Every ACTIVE state has one; on timeout the
# object is routed to REJECT and we return to IDLE with fault_count++. IDLE is
# deliberately excluded — it is the resting state waiting for an object and
# must not fault just because the conveyor is quiet.
TIMEOUTS = {
    "OBJECT_DETECTED": 3.0,
    "CAPTURE": 2.0,
    "CLASSIFY": 3.0,
    "READ_SENSORS": 2.0,
    "FUSE": 1.0,
    "SORT": 8.0,
    "VERIFY": 3.0,
}

# --sim pacing: seconds the feeder waits in IDLE before the next object arrives.
SIM_IDLE_WAIT_S = 1.5

# ─────────────────────────────────────────────────────────────────────────
# Dashboard (Phase 5)
# ─────────────────────────────────────────────────────────────────────────
DASH_HOST = "0.0.0.0"
DASH_PORT = 5000
STREAM_FPS = 10              # cap the MJPEG stream so it can't hog the CPU
JPEG_QUALITY = 60           # quality for the single per-iteration encode
