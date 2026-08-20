"""
main.py — the sorting state machine.

  IDLE -> OBJECT_DETECTED -> CAPTURE -> CLASSIFY -> READ_SENSORS -> FUSE
       -> SORT -> VERIFY -> IDLE

Every ACTIVE state has a timeout; on timeout (or any error) the object is routed
to REJECT, fault_count is incremented, and we return to IDLE. Never guess.
IDLE has no timeout — it's the resting state waiting for an object.

Run:
  python main.py --sim          # no camera, no GPIO, synthetic objects + dashboard
  python main.py --sim --once   # a single cycle, for debugging
  python main.py                # real camera path (Pi / webcam); mock hw if configured
"""
import argparse
import random
import threading
import time

import cv2
import numpy as np

import classifier
import config
import decision
import logger
import state
import vision
from sensors import make_sensors
from servo_controller import make_servos

ACTIVE_LABELS = ("PLASTIC", "METAL", "ORGANIC")


class StateTimeout(Exception):
    pass


# ─────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────
def transition(name):
    state.update("system", state=name)
    print(f"[state] {name}")


def check_timeout(name, t0):
    if time.time() - t0 > config.TIMEOUTS[name]:
        raise StateTimeout(f"{name} exceeded {config.TIMEOUTS[name]}s")


def publish(frame):
    """Encode the frame ONCE and hand the bytes to state for the MJPEG stream.
    The dashboard route only reads these bytes — it never encodes."""
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, config.JPEG_QUALITY])
    if ok:
        state.set_frame(buf.tobytes())


def outcome_key(result):
    if result.source == "FAULT":
        return "FAULT"
    return result.label if result.label in ACTIVE_LABELS else "REJECT"


# ─────────────────────────────────────────────────────────────────────────
# --sim object feeder
# ─────────────────────────────────────────────────────────────────────────
class SimFeeder:
    """Synthetic empty-tray background + on-demand object frames with a known
    true class, so a full cycle runs with no camera. If a real background and
    captured images exist, it replays those instead for a more realistic demo."""

    COLORS = {"plastic": (200, 120, 40), "metal": (170, 170, 175), "organic": (40, 150, 60)}

    def __init__(self):
        self.bg = np.full((config.FRAME_H, config.FRAME_W, 3), 60, np.uint8)
        self.raw = sorted(config.RAW_DIR.glob("*.jpg"))
        self.labels = self._load_labels()
        if config.BACKGROUND_PATH.exists() and self.raw:
            vision.load_background()
            self.use_real = True
            print(f"[sim] replaying {len(self.raw)} captured images against the real background")
        else:
            vision._BACKGROUND = self.bg.copy()
            self.use_real = False
            print("[sim] no dataset found — generating synthetic objects")

    def _load_labels(self):
        m = {}
        if config.MANIFEST_CSV.exists():
            import csv
            with open(config.MANIFEST_CSV, newline="") as f:
                for r in csv.DictReader(f):
                    m[r["image_id"]] = r["label"]
        return m

    def next_object(self):
        """Return (frame, is_metal)."""
        if self.use_real:
            path = random.choice(self.raw)
            label = self.labels.get(path.stem, "plastic")
            return cv2.imread(str(path)), (label == "metal")
        cls = random.choice(config.CLASSES)
        frame = self.bg.copy()
        x, y, w, h = config.ROI
        cx = x + w // 2 + random.randint(-40, 40)
        cy = y + h // 2 + random.randint(-40, 40)
        cv2.circle(frame, (cx, cy), random.randint(55, 80), self.COLORS[cls], -1)
        return frame, (cls == "metal")


# ─────────────────────────────────────────────────────────────────────────
# State bodies that can block get their own deadline loops
# ─────────────────────────────────────────────────────────────────────────
def wait_for_object(sim, sensors, feeder, grabber):
    """IDLE: arm the metal window, then wait for an object at the tray.
    Returns the sim frame (or None on the real path). No timeout — resting."""
    sensors.latch_metal_start()  # arm before the slide; metal latches on the edge
    if sim:
        time.sleep(config.SIM_IDLE_WAIT_S)
        frame, is_metal = feeder.next_object()
        # emulate the slide over the inductive sensor, then arrival at the tray
        if is_metal:
            sensors.set_metal(True)
            sensors.set_metal(False)
        sensors.set_ir(True)
        return frame
    # real path: poll IR until an object rests on the tray
    while not sensors.read_ir():
        time.sleep(0.02)
    return None


def verify_cleared(sim, sensors):
    """VERIFY: IR must read clear after sorting. One retry, then FAULT."""
    for _ in range(2):
        if sim:
            sensors.set_ir(False)  # object dropped through the open gate
        t0 = time.time()
        while time.time() - t0 < config.TIMEOUTS["VERIFY"] / 2:
            if not sensors.read_ir():
                return
            time.sleep(0.05)
    raise StateTimeout("VERIFY: IR never cleared (object stuck?) after one retry")


# ─────────────────────────────────────────────────────────────────────────
# One full cycle
# ─────────────────────────────────────────────────────────────────────────
def cycle(sim, sensors, servos, feeder, grabber):
    transition("IDLE")

    # act on a dashboard background-recapture request (real camera only)
    if state.consume_bg_request() and grabber is not None:
        f = grabber.read()
        if f is not None:
            vision.save_background(f)
            print("[bg] background re-captured on dashboard request")

    sim_frame = wait_for_object(sim, sensors, feeder, grabber)

    image_id = time.strftime("%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
    ts = time.strftime("%Y-%m-%dT%H:%M:%S")
    cv_probs, metal_flag, area = {}, False, 0
    mask = contour = frame = result = annotated = None
    target = "REJECT"
    sort_success = False

    try:
        transition("OBJECT_DETECTED")
        t0 = time.time()
        # object is on the tray (IR true); metal already latched during the slide
        check_timeout("OBJECT_DETECTED", t0)

        transition("CAPTURE")
        t0 = time.time()
        frame = sim_frame
        while frame is None and time.time() - t0 < config.TIMEOUTS["CAPTURE"]:
            time.sleep(0.02)
            frame = grabber.read()
        if frame is None:
            raise StateTimeout("CAPTURE: no frame from camera")
        publish(vision.annotate(frame, None, "capturing", 0.0))
        check_timeout("CAPTURE", t0)

        transition("CLASSIFY")
        t0 = time.time()
        mask, contour, area = vision.segment(frame)
        cv_probs = classifier.predict(frame, mask, contour)
        state.update("current", image_id=image_id, contour_area=int(area), cv_probs=cv_probs)
        check_timeout("CLASSIFY", t0)

        transition("READ_SENSORS")
        t0 = time.time()
        metal_flag = sensors.latch_metal_result()
        ir_present = sensors.read_ir()
        state.update("sensors", ir_present=ir_present, metal_flag=metal_flag)
        check_timeout("READ_SENSORS", t0)

        transition("FUSE")
        t0 = time.time()
        result = decision.fuse(cv_probs, metal_flag, ir_present, contour is not None)
        state.update("current", label=result.label, confidence=round(result.confidence, 3),
                     margin=round(result.margin, 3), source=result.source, reason=result.reason)
        print(f"[fuse] {result.label} via {result.source} conf={result.confidence:.2f} :: {result.reason}")
        check_timeout("FUSE", t0)

        transition("SORT")
        t0 = time.time()
        target = result.label if result.label in ACTIVE_LABELS else "REJECT"
        servos.sort_to(target)
        sort_success = True
        annotated = vision.annotate(frame, contour, result.label, result.confidence)
        publish(annotated)
        check_timeout("SORT", t0)

        transition("VERIFY")
        verify_cleared(sim, sensors)

    except Exception as e:
        # Any fault/timeout: safe-route to REJECT, count it, keep the loop alive.
        print(f"[FAULT] {e}")
        # keep the CV numbers we had (if any) but stamp the outcome as FAULT
        conf = result.confidence if result else 0.0
        mgn = result.margin if result else 0.0
        result = decision.FusionResult("UNKNOWN", conf, mgn, "FAULT", str(e))
        target = "REJECT"
        sort_success = False
        state.increment("system", "fault_count")
        state.update("system", last_fault=str(e))
        try:
            servos.home()
            servos.sort_to("REJECT")
        except Exception as e2:
            print(f"[FAULT] recovery move failed: {e2}")

    finally:
        # Bookkeeping + logging are best-effort: never let them break the loop.
        try:
            if result is not None:
                state.increment("counts", outcome_key(result))
                state.increment("bins", target)
                if frame is not None:
                    if annotated is None:
                        annotated = vision.annotate(frame, contour, result.label, result.confidence)
                    publish(annotated)
                    logger.log_event(ts, image_id, result, metal_flag, cv_probs, area,
                                     sort_success, annotated)
                state.push_recent({
                    "image_id": image_id, "label": result.label, "source": result.source,
                    "confidence": round(result.confidence, 2), "reason": result.reason,
                    "area": int(area), "sort_success": sort_success,
                })
        except Exception as e:
            print(f"[warn] logging/bookkeeping failed (loop continues): {e}")


# ─────────────────────────────────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────────────────────────────────
def run(sim, once, dashboard_on):
    print(f"[main] starting  sim={sim}  once={once}  mock_hw={config.MOCK_HARDWARE}")
    sensors = make_sensors()
    servos = make_servos()

    if dashboard_on:
        # A dashboard failure must NEVER stop the sorting loop (CLAUDE.md).
        try:
            import dashboard
            threading.Thread(target=dashboard.run, daemon=True).start()
            print(f"[dash] dashboard at http://localhost:{config.DASH_PORT}")
        except Exception as e:
            print(f"[warn] dashboard failed to start (continuing): {e}")

    feeder = SimFeeder() if sim else None
    grabber = None
    if not sim:
        from capture_dataset import FrameGrabber  # reuse the threaded grabber
        grabber = FrameGrabber(config.CAMERA_INDEX)
        vision.load_background()

    servos.home()
    try:
        while True:
            cycle(sim, sensors, servos, feeder, grabber)
            if once:
                break
    except KeyboardInterrupt:
        print("\n[main] Ctrl-C — shutting down")
    finally:
        print("[shutdown] homing servos, releasing resources")
        try:
            servos.home()
            servos.detach_all()
        except Exception as e:
            print(f"[warn] servo shutdown failed: {e}")
        if grabber is not None:
            grabber.stop()
        sensors.cleanup()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true", help="no camera/GPIO, synthetic objects")
    ap.add_argument("--once", action="store_true", help="run a single cycle and exit")
    ap.add_argument("--no-dashboard", action="store_true", help="don't start the Flask dashboard")
    args = ap.parse_args()
    run(sim=args.sim, once=args.once, dashboard_on=not args.no_dashboard and not args.once)


if __name__ == "__main__":
    main()
