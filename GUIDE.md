# Waste Sorter — Complete Usage Guide

Automated waste segregation (**plastic / metal / organic / reject**) built for a
Raspberry Pi with a webcam, an inductive metal sensor, IR sensors, and two
servos. It runs **fully in simulation on a laptop** with no hardware, and the
same code drives the real machine on Day 2 by flipping one flag.

This document covers everything: components, install, day-to-day operation,
building a dataset, training, how the logic works, and hardware bring-up.

> New here? Read in this order: **1. Components → 2. Software setup →
> 3. Run in simulation → 5. Build a dataset → 6. Train.** Everything else is
> reference.

---

## Table of contents
1. [What it does](#1-what-it-does)
2. [Components required](#2-components-required)
3. [Software setup](#3-software-setup)
4. [Running in simulation](#4-running-in-simulation)
5. [The dashboard](#5-the-dashboard)
6. [Building a dataset](#6-building-a-dataset)
7. [Training the classifier](#7-training-the-classifier)
8. [How a decision is made](#8-how-a-decision-is-made)
9. [The sorting state machine](#9-the-sorting-state-machine)
10. [Configuration reference](#10-configuration-reference)
11. [Day 2 — hardware bring-up](#11-day-2--hardware-bring-up)
12. [Troubleshooting](#12-troubleshooting)
13. [File map](#13-file-map)

---

## 1. What it does

An object slides down a ramp, passes over an **inductive sensor** (metal
detector), and comes to rest on an inspection **tray**. A top-down webcam
photographs it. The system then:

1. **Segments** the object from a stored empty-tray background.
2. **Classifies** it with a scikit-learn model on handcrafted features (colour,
   gloss, shape, texture) — *no neural network, no YOLO*.
3. **Fuses** the camera's guess with the metal sensor and IR presence sensor.
4. **Routes** it: the rotating **chute** presets to one of four bins, *then* the
   trapdoor **gate** opens and drops the object.

**Core safety rule, enforced in code:** decide first, never guess. Anything
uncertain — low confidence, a sensor conflict, a timeout, any fault — goes to
the **REJECT** bin. The chute never moves while the gate is open.

---

## 2. Components required

### 2.1 Software (needed today, laptop)
| Package | Version | Why |
|---|---|---|
| `opencv-python` | 4.7.0.72 | camera, segmentation, features |
| `numpy` | 1.26.4 | arrays |
| `scikit-learn` | 1.5.1 | the classifier + GroupKFold |
| `joblib` | 1.5.2 | save/load the model |
| `flask` | 3.1.2 | the dashboard |

Python **3.9+** and a working webcam (only needed for `capture_dataset.py`; the
main loop runs headless with `--sim`).

### 2.2 Hardware (Day 2, on the Pi)
| Part | Detail |
|---|---|
| Raspberry Pi 4 (4 GB) | Bookworm 64-bit, console mode |
| USB webcam | mounted ~25 cm above the tray, top-down |
| 2× MG90S servos | one GATE (trapdoor), one CHUTE (bin selector) |
| PCA9685 | 16-channel PWM driver, drives both servos over I²C |
| LJ12A3-4-Z/BX | inductive proximity sensor, **NPN NO, 12 V** |
| 2× FC-51 | IR presence modules (tray entry + gate exit) |
| **Separate 5 V 3 A supply** | **for the servos only — never the Pi's 5 V rail** |
| 12 V supply | for the inductive sensor |
| Level shifting | voltage divider / optocoupler for the 12 V sensor → 3.3 V GPIO |

> ⚠️ The inductive sensor's output swings to **12 V**. The Pi's GPIO tolerates
> only **3.3 V**. You **must** drop that signal (voltage divider or optocoupler)
> before it touches a GPIO pin, or you will destroy the Pi.

### 2.3 Pi-only Python packages (Day 2)
Commented out in `requirements.txt`, uncomment on the Pi:
```
gpiozero
lgpio                                # gpiozero backend (RPi.GPIO is broken on Bookworm)
adafruit-circuitpython-pca9685
adafruit-circuitpython-motor
```

---

## 3. Software setup

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS / Pi
pip install -r requirements.txt
```

Verify:
```bash
python -c "import config, vision, decision; print('ok')"
python test_decision.py        # should print 11/11 checks passed
```

`data/` and `models/` directories are created automatically on first import of
`config.py`; both are git-ignored.

---

## 4. Running in simulation

No camera, no GPIO — synthetic objects flow through the real state machine.

```bash
python main.py --sim                 # full sim: objects + mock hardware + dashboard
python main.py --sim --once          # one cycle, then exit (debugging)
python main.py --sim --no-dashboard  # sim without the Flask dashboard
python main.py                       # real-camera path (Pi / attached webcam)
```

**What you'll see in the terminal** — one line per state transition, then the
fusion verdict and the servo sequence, e.g.:

```
[state] FUSE
[fuse] METAL via SENSOR conf=0.99 :: inductive sensor positive
[state] SORT
[servo] chute -> METAL
[servo] chute detached (torque off)
[servo] gate -> OPEN
[servo] gate -> CLOSED
[servo] gate detached (torque off)
[state] VERIFY
```

Press **Ctrl-C** for a clean shutdown — it homes the servos and releases the
camera.

> Until you train a model, non-metal objects all route to **REJECT** (the
> classifier returns a uniform distribution, and the decision layer refuses to
> guess). Metal is still decided correctly by the sensor. This is expected —
> see §6–7 to make CV come alive.

**Flags**

| Flag | Effect |
|---|---|
| `--sim` | synthetic objects, mock sensors + servos, **no GPIO imports** |
| `--once` | run a single cycle and exit (also disables the dashboard) |
| `--no-dashboard` | don't start the Flask thread |

---

## 5. The dashboard

With `python main.py --sim` running, open **http://localhost:5000**.

It is **read-only** — there are deliberately no actuator controls, and a
dashboard failure can never stop the sorting loop (it runs in a daemon thread).

| Area | Shows |
|---|---|
| Live video (left) | MJPEG stream — the headless replacement for `cv2.imshow` |
| State | current state-machine state, big |
| Label + confidence | the fused decision and why (`reason`) |
| CV probabilities | three bars: plastic / metal / organic |
| Indicators | IR presence and metal flag, green when active |
| Contour area | segmented object size in pixels |
| Gate / chute | servo positions, "chute moving" while it rotates |
| Faults | fault count and last fault message |
| Counts | running totals per bin |
| Recent | the 10 most recent events as thumbnails, click to enlarge |

If the browser loses the server it shows a red **DISCONNECTED** banner and keeps
retrying — it never stops polling.

**Endpoints** (for scripting/debugging):

| Route | Returns |
|---|---|
| `GET /` | the HTML page |
| `GET /api/status` | full state snapshot as JSON |
| `GET /api/events?n=50` | tail of `data/events.csv` as JSON |
| `GET /stream.mjpg` | multipart MJPEG video |
| `GET /snapshot/<id>.jpg` | one annotated event snapshot |
| `POST /api/background` | ask the vision loop to re-capture the background |

---

## 6. Building a dataset

The capture tool does **two jobs at once**: it collects labelled images **and**
validates that your lighting/background are good enough to segment.

```bash
python capture_dataset.py
```

A window opens with **two panes side by side**:
- **Left** — the raw camera frame with the ROI rectangle drawn.
- **Right** — the live segmentation (background subtraction → threshold →
  morphology → largest contour), with the contour area and mean-diff printed.

**The right pane is the whole point.** Before capturing anything, confirm it
shows one **clean, solid outline** hugging your test object — not a speckled or
broken blob. If it's noisy, fix your lighting/background or tune the thresholds
(§10) before collecting data.

### Keys
| Key | Action |
|---|---|
| `b` | capture / overwrite the empty-tray **background** reference (saved to disk) |
| `n` | start a **new physical object** — prompts in the terminal for a label (`p`/`m`/`o`) and assigns the next `object_id` |
| `SPACE` | save the current frame as one **pose** of the current object |
| `u` | **undo** the last save (deletes the file and the manifest row) |
| `q` | quit (prints a per-class summary) |

### Workflow
1. Clear the tray, press **`b`** to store the background.
2. Place object #1, press **`n`**, type `p`/`m`/`o` in the terminal.
3. Press **`SPACE`** several times, rotating/repositioning the object between
   presses to capture different **poses**.
4. Press **`n`** again for the next physical object, and so on.
5. Press **`q`** — read the summary; aim for a balanced set.

### Why `object_id` matters (do not skip this)
Every pose of the *same* bottle shares one `object_id`. Training splits by
`object_id` with **GroupKFold**, so the model is always tested on objects it has
**never seen**. A random split would leak poses of the same bottle across
train/test and make the accuracy number a lie. The tool enforces one
`object_id` per `n` press.

### Saves are gated (bad frames poison the set)
A frame is **refused** — with a printed reason — if:
- no background has been captured yet, or
- no contour is found, or
- the contour area is outside `[MIN_CONTOUR_AREA, MAX_CONTOUR_AREA]`.

### Storage
```
data/raw/<image_id>.jpg
data/manifest.csv   columns: image_id,label,object_id,pose_index,timestamp,contour_area
data/background.jpg
```

**Rules of thumb for a decent hackathon model:** ≥ 8–10 distinct physical
objects **per class**, ≥ 5 poses each. More distinct objects beats more poses.

---

## 7. Training the classifier

```bash
python train_classifier.py
```

What it does:
- Reads `data/manifest.csv`, segments + extracts **16 features** per image.
- Evaluates with **GroupKFold(5)** on `object_id` (never a random split).
- Compares **LogisticRegression vs RandomForest**, prints per-fold accuracy,
  mean accuracy, a **confusion matrix**, and the top feature weights.
- Refits the winner on all data and saves it to **`models/classifier.joblib`**
  (with feature names + class order).

The **16 features** (`vision.FEATURE_NAMES`):
- **Colour** — mean/std of H,S,V inside the mask; fraction of pixels in the
  organic hue band.
- **Gloss** — fraction of bright+desaturated pixels (metal/shine signature);
  max local contrast.
- **Shape** — normalised area, aspect ratio, extent, solidity, circularity.
- **Texture** — Laplacian variance, Canny edge density.

Once the model exists, restart `main.py` — `classifier.predict` loads it at
import and CV probabilities start driving decisions. To swap in a different
model later (e.g. MobileNetV2 embeddings), keep the
`predict(frame, mask, contour) -> {"plastic", "metal", "organic"}` signature and
nothing else changes.

---

## 8. How a decision is made

All fusion lives in `decision.py` as a **pure function** (no I/O, fully tested):

```python
fuse(cv_probs, metal_flag, ir_present, contour_found) -> FusionResult
# FusionResult: label, confidence, margin, source, reason, cv_agreed
```

Logic, in order:

0. **Fault check** — no IR presence or no contour → `UNKNOWN`, source `FAULT`.
1. **Sensor override** — `metal_flag` true → `METAL`, confidence 0.99, source
   `SENSOR`. (Records whether CV agreed, for the dashboard.)
2. **Suppress + renormalise** — sensor says *not metal*, so zero the metal
   probability and renormalise plastic vs organic to sum to 1.
3. **Confidence + margin gates** —
   - `top1 ≥ CONF_HIGH` **and** `margin ≥ MARGIN_HIGH` → confident, source `CV`
   - else `top1 ≥ CONF_LOW` **and** `margin ≥ MARGIN_LOW` → tentative, `CV_LOW`
   - else → `UNKNOWN`, source `REJECT`
4. **Conflict case** — CV's top pick was metal but the sensor disagreed (foil
   wrapper / shiny plastic) → `UNKNOWN`, `REJECT`, "CV saw metal, sensor
   disagreed".

Every threshold comes from `config.py`. Run the tests any time:
```bash
python test_decision.py
```

---

## 9. The sorting state machine

```
IDLE → OBJECT_DETECTED → CAPTURE → CLASSIFY → READ_SENSORS → FUSE → SORT → VERIFY → IDLE
                                                                   │
                    any active state ── timeout / error ──► FAULT ─┴─► REJECT bin → IDLE
```

- Every **active** state has a timeout; on timeout (or any exception) the object
  is routed to REJECT, `fault_count` increments, and the loop returns to IDLE.
- **IDLE** is the resting state and deliberately has **no** timeout — it should
  not fault just because the ramp is quiet.
- **SORT** enforces the invariant: preset the chute *while the gate is closed*,
  let it settle (dwell scales with travel distance), detach the chute, open the
  gate, dwell, close, recover, detach.
- **VERIFY** confirms IR reads clear after the drop; it retries once, then
  faults.

Every event is logged to `data/events.csv` (13 columns incl. the CV
probabilities and the outcome) and an annotated snapshot is written to
`data/events/<image_id>.jpg`.

---

## 10. Configuration reference

Everything lives in `config.py`. The values you'll actually tune:

| Constant | Default | Meaning |
|---|---|---|
| `SIM_MODE` / `MOCK_HARDWARE` | `True` / `True` | flip both to `False` on the Pi |
| `CAMERA_INDEX` | `0` | change if the webcam isn't `/dev/video0` |
| `FRAME_W`, `FRAME_H` | `640`, `480` | capture resolution |
| `ROI` | `(120, 60, 400, 360)` | tray region `(x, y, w, h)` within the frame |
| `DIFF_THRESHOLD` | `25` | abs-diff level that counts as "object" |
| `MORPH_KERNEL` | `5` | open/close kernel size (raise to de-speckle) |
| `MIN_CONTOUR_AREA` | `1500` | reject specks below this |
| `MAX_CONTOUR_AREA` | `120000` | reject blobs above this (lighting drift) |
| `CONF_HIGH` / `MARGIN_HIGH` | `0.70` / `0.25` | confident-CV gate |
| `CONF_LOW` / `MARGIN_LOW` | `0.55` / `0.15` | tentative-CV gate |
| `TIMEOUTS` | dict | per-state timeouts (seconds) |
| `DASH_PORT` | `5000` | dashboard port |

Tune segmentation against the **right pane** of `capture_dataset.py`: if the
outline is speckly, raise `DIFF_THRESHOLD` or `MORPH_KERNEL`; if it's chopping
the object up, lower them.

---

## 11. Day 2 — hardware bring-up

1. **Clone + install on the Pi**
   ```bash
   git clone <repo> && cd innohack
   python -m venv venv && source venv/bin/activate
   pip install -r requirements.txt
   # then uncomment and install the Pi-only deps in requirements.txt
   pip install gpiozero lgpio adafruit-circuitpython-pca9685 adafruit-circuitpython-motor
   ```

2. **Wire it up**
   - PCA9685 → Pi I²C (SDA/SCL, 3.3 V logic, GND). Servos to PCA9685 channels,
     powered from the **separate 5 V 3 A supply** (common GND with the Pi).
   - FC-51 IR modules → GPIO (3.3 V safe).
   - LJ12A3 inductive sensor → 12 V supply, output through a **voltage divider
     or optocoupler** down to 3.3 V, then to a GPIO. **Do not** wire 12 V to the
     Pi directly.

3. **Fill in `config.py`** (all currently `None` TODO placeholders):
   ```python
   MOCK_HARDWARE = False            # and SIM_MODE = False
   PIN_IR_ENTRY, PIN_IR_EXIT, PIN_METAL          # BCM pin numbers
   SERVO_GATE_CHANNEL, SERVO_CHUTE_CHANNEL       # PCA9685 channels
   GATE_CLOSED_ANGLE, GATE_OPEN_ANGLE            # degrees
   CHUTE_ANGLES = {PLASTIC:…, METAL:…, ORGANIC:…, REJECT:…}
   ```

4. **Calibrate servos** with a tiny scratch script (set one angle, observe),
   *before* running the loop. Then bench-test the invariant: the chute must be
   physically unable to move while the gate is open.

5. **Capture a real dataset** with the mounted webcam (§6), **train** (§7).

6. **Run for real**
   ```bash
   python main.py            # no --sim; uses the real camera, sensors, servos
   ```
   Watch the dashboard at `http://<pi-ip>:5000` from your laptop.

---

## 12. Troubleshooting

| Symptom | Fix |
|---|---|
| `Could not open camera index 0` | wrong `CAMERA_INDEX`, or another app owns the camera |
| `[warn] v4l2-ctl not found` | normal on Windows/macOS — it's a Linux-only exposure lock, ignore |
| Right pane is all noise | lighting/background changed — press `b` to re-capture background; raise `DIFF_THRESHOLD` |
| Every save refused | no background captured (`b`), or object area outside the min/max band |
| Everything routes to REJECT | no trained model yet — run `capture_dataset.py` then `train_classifier.py` |
| Training: "need ≥2 distinct objects" | capture more physical objects (different `object_id`s), not just poses |
| Dashboard shows DISCONNECTED | the loop process stopped; it keeps retrying, just restart `main.py` |
| `/api/status` hangs | ensure Flask runs with `threaded=True` (it does by default here) |
| Import error for `gpiozero` on laptop | expected and harmless — real backends are only imported when `MOCK_HARDWARE=False` |

---

## 13. File map

| File | Role |
|---|---|
| `CLAUDE.md` | project charter + non-negotiable invariants |
| `config.py` | every constant; hardware pins/angles as TODO |
| `capture_dataset.py` | dataset capture + live segmentation validator |
| `vision.py` | `segment` · `extract_features` (16) · `annotate` |
| `train_classifier.py` | GroupKFold training, saves the model |
| `classifier.py` | stable `predict(frame, mask, contour)` + uniform fallback |
| `decision.py` | pure sensor-fusion function |
| `test_decision.py` | fusion unit tests (no pytest) |
| `sensors.py` | IR + metal, mock/real backends |
| `servo_controller.py` | gate + chute, safety invariant asserted |
| `logger.py` | event CSV + annotated snapshots |
| `state.py` | lock-guarded shared state for the dashboard |
| `main.py` | the state machine + `--sim` object feeder |
| `dashboard.py` | read-only Flask dashboard |

---

*This is a 48-hour hackathon prototype. Small files, obvious procedural code —
built to be debugged at 2am. See `CLAUDE.md` for the design constraints.*
