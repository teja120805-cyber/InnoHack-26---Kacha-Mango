# Waste Sorter — 48hr hackathon prototype

Automated waste segregation (plastic / metal / organic / reject) with a
Raspberry Pi, USB webcam, inductive metal sensor, IR sensors, and two servos.
Runs fully in **simulation** on a laptop with no hardware.

See [CLAUDE.md](CLAUDE.md) for hardware, physical flow, and the non-negotiable
invariants. All constants live in [config.py](config.py).

## Setup

```
python -m venv venv
venv\Scripts\activate        # Windows;  source venv/bin/activate on Linux/Pi
pip install -r requirements.txt
```

## Run

```
python main.py --sim                 # full sim: synthetic objects, mock hw, dashboard
python main.py --sim --once          # a single cycle then exit (debugging)
python main.py --sim --no-dashboard  # sim without the Flask dashboard
```

With `--sim` running, open the dashboard at **http://localhost:5000** — live
video (the headless replacement for `cv2.imshow`), current state, CV
probabilities, sensor/servo status, counts, and recent event thumbnails.

## Build a dataset & train (needed before CV predictions do anything)

```
python capture_dataset.py    # b=background, n=new object, SPACE=save pose, u=undo, q=quit
python train_classifier.py   # GroupKFold on object_id, saves models/classifier.joblib
```

Until a model exists, `classifier.predict` returns a uniform distribution, so
every non-metal object routes to REJECT by design (never guess). Metal is
decided by the inductive sensor regardless.

## Tests

```
python test_decision.py      # sensor-fusion logic, plain asserts, no pytest
```

## Pipeline

```
capture_dataset.py ─▶ data/raw + manifest.csv
train_classifier.py ─▶ models/classifier.joblib
main.py: IDLE ▶ OBJECT_DETECTED ▶ CAPTURE ▶ CLASSIFY ▶ READ_SENSORS
              ▶ FUSE (decision.py) ▶ SORT (servo_controller.py) ▶ VERIFY ▶ IDLE
         events ─▶ data/events.csv + data/events/<id>.jpg   (dashboard.py reads these)
```

## Day 2 (hardware) checklist
- In [config.py](config.py): set `MOCK_HARDWARE = False`, fill the TODO GPIO
  pins, servo channels, angles, and dwell timings.
- Install the Pi-only deps commented in [requirements.txt](requirements.txt).
- Servos on a **separate 5V 3A supply**, never the Pi's 5V rail.
