"""
capture_dataset.py — build a labelled image dataset AND, at the same time,
sanity-check that our lighting + background are good enough to segment.

The RIGHT preview pane is the whole point: it shows the live segmentation
(absdiff vs stored background -> threshold -> morph -> largest contour) so we
can SEE whether a captured frame will yield a clean solid outline before we
save it. Bad frames poison the dataset, so saving is gated on the same
segmentation the model will use later.

Keys:
  b     capture / overwrite the empty-tray background reference (saved to disk)
  n     start a NEW physical object; prompt for label (p/m/o), auto object_id
  SPACE save current frame as one pose of the current object
  u     undo the last save (delete file + manifest row)
  q     quit  (prints a per-class summary)

Storage:
  data/raw/<image_id>.jpg
  data/manifest.csv : image_id,label,object_id,pose_index,timestamp,contour_area

object_id identifies the PHYSICAL object — every pose of the same bottle shares
one id. We split train/test by object_id with GroupKFold later, never randomly,
so the model is always tested on objects it has never seen.
"""
import csv
import shutil
import subprocess
import threading
import time
from datetime import datetime

import cv2
import numpy as np

import config

LABELS = {"p": "plastic", "m": "metal", "o": "organic"}
MANIFEST_COLS = ["image_id", "label", "object_id", "pose_index", "timestamp", "contour_area"]


# ─────────────────────────────────────────────────────────────────────────
# Threaded grabber — holds ONLY the latest frame so we never process a stale
# buffered one. This is the single class in the file, on purpose.
# ─────────────────────────────────────────────────────────────────────────
class FrameGrabber:
    def __init__(self, index):
        self.cap = cv2.VideoCapture(index)
        # MJPG + fixed resolution + a 1-frame buffer keep latency low.
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_H)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera index {index}")
        self.lock = threading.Lock()
        self.frame = None
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            ok, f = self.cap.read()
            if ok:
                with self.lock:
                    self.frame = f
            else:
                time.sleep(0.005)

    def read(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def flush(self, n=config.WARMUP_FRAMES):
        # Let n fresh frames arrive after a pause (input() prompt, startup) so
        # exposure/white-balance settle before we trust what we see.
        for _ in range(n):
            time.sleep(1.0 / config.TARGET_FPS)
            self.read()

    def stop(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.cap.release()


def apply_v4l2_controls():
    """Lock exposure + white balance via v4l2-ctl (Linux/Pi only).
    Never crashes: missing tool or unsupported control just prints a warning."""
    if shutil.which("v4l2-ctl") is None:
        print("[warn] v4l2-ctl not found (normal on Windows/macOS) — skipping exposure lock")
        return
    for name, value in config.V4L2_CONTROLS:
        try:
            subprocess.run(["v4l2-ctl", "-d", config.V4L2_DEVICE, "--set-ctrl", f"{name}={value}"],
                           check=True, capture_output=True, timeout=2)
        except Exception as e:
            print(f"[warn] v4l2 control {name}={value} not applied ({type(e).__name__})")


def segment(frame, background):
    """absdiff vs background -> blur -> threshold -> open+close -> largest
    contour. Returns (mask, contour_or_None, area, mean_abs_diff). All work
    happens inside the ROI; contour is in ROI-local coordinates."""
    x, y, w, h = config.ROI
    roi = frame[y:y + h, x:x + w]
    bg = background[y:y + h, x:x + w]
    diff = cv2.absdiff(roi, bg)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (config.BLUR_KERNEL, config.BLUR_KERNEL), 0)
    mean_diff = float(gray.mean())
    _, mask = cv2.threshold(gray, config.DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (config.MORPH_KERNEL, config.MORPH_KERNEL))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return mask, None, 0.0, mean_diff
    c = max(contours, key=cv2.contourArea)
    return mask, c, float(cv2.contourArea(c)), mean_diff


def build_preview(frame, background):
    """Left = raw frame + ROI box. Right = segmentation result + readouts.
    Returns (combined_image, contour, area) so the save path reuses the exact
    same segmentation the human just looked at."""
    x, y, w, h = config.ROI
    left = frame.copy()
    cv2.rectangle(left, (x, y), (x + w, y + h), (0, 255, 255), 2)

    right = np.zeros_like(frame)
    contour, area, mean_diff = None, 0.0, 0.0
    if background is None:
        cv2.putText(right, "NO BACKGROUND - press b", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    else:
        mask, contour, area, mean_diff = segment(frame, background)
        right[y:y + h, x:x + w] = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        if contour is not None:
            # shift ROI-local contour back into full-frame coordinates to draw
            cv2.drawContours(right, [contour + (x, y)], -1, (0, 255, 0), 2)
        ok, why = saveable(background, contour, area)
        colour = (0, 255, 0) if ok else (0, 0, 255)
        cv2.putText(right, f"area={int(area)}  meandiff={mean_diff:.1f}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
        cv2.putText(right, "SAVEABLE" if ok else why, (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
    return np.hstack([left, right]), contour, area


def saveable(background, contour, area):
    """Gate shared by preview and the SPACE handler. (ok, reason)."""
    if background is None:
        return False, "no background"
    if contour is None:
        return False, "no contour"
    if area < config.MIN_CONTOUR_AREA:
        return False, f"area {int(area)} < MIN {config.MIN_CONTOUR_AREA}"
    if area > config.MAX_CONTOUR_AREA:
        return False, f"area {int(area)} > MAX {config.MAX_CONTOUR_AREA}"
    return True, "ok"


# ─────────────────────────────────────────────────────────────────────────
# Manifest helpers — the whole CSV is rewritten on every change so undo is
# trivial and the file on disk always matches memory.
# ─────────────────────────────────────────────────────────────────────────
def load_manifest():
    if not config.MANIFEST_CSV.exists():
        return []
    with open(config.MANIFEST_CSV, newline="") as f:
        return list(csv.DictReader(f))


def write_manifest(rows):
    with open(config.MANIFEST_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLS)
        w.writeheader()
        w.writerows(rows)


def print_summary(rows):
    print("\n===== dataset summary =====")
    print(f"{'class':<10}{'images':>8}{'objects':>10}")
    for cls in config.CLASSES:
        imgs = [r for r in rows if r["label"] == cls]
        objs = {r["object_id"] for r in imgs}
        print(f"{cls:<10}{len(imgs):>8}{len(objs):>10}")
    print(f"{'TOTAL':<10}{len(rows):>8}{len({r['object_id'] for r in rows}):>10}")


def main():
    apply_v4l2_controls()
    grabber = FrameGrabber(config.CAMERA_INDEX)
    grabber.flush()  # discard the first frames at startup

    background = None
    if config.BACKGROUND_PATH.exists():
        background = cv2.imread(str(config.BACKGROUND_PATH))
        print(f"[info] loaded existing background {config.BACKGROUND_PATH}")

    rows = load_manifest()
    next_img = max((int(r["image_id"]) for r in rows), default=0) + 1
    cur_object_id = max((int(r["object_id"]) for r in rows), default=0)
    cur_label = None
    cur_pose = 0
    last_saved = None  # (row, filepath) for undo

    print("keys: [b]ackground  [n]ew object  [space]save  [u]ndo  [q]uit")
    if rows:
        print(f"[info] resuming: {len(rows)} images, next object_id will be {cur_object_id + 1}")

    while True:
        frame = grabber.read()
        if frame is None:
            time.sleep(0.01)
            continue

        preview, contour, area = build_preview(frame, background)
        banner = f"obj#{cur_object_id} {cur_label or '-'} pose{cur_pose}" if cur_label else "press [n] to start an object"
        cv2.putText(preview, banner, (20, config.FRAME_H - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.imshow("capture (left=raw  right=segmentation)", preview)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("b"):
            background = frame.copy()
            cv2.imwrite(str(config.BACKGROUND_PATH), background)
            grabber.flush()
            print(f"[bg] background saved -> {config.BACKGROUND_PATH}")

        elif key == ord("n"):
            choice = input("label for new object (p=plastic m=metal o=organic): ").strip().lower()
            grabber.flush()  # camera kept running; let it re-settle after the pause
            if choice not in LABELS:
                print(f"[skip] '{choice}' is not p/m/o — no object started")
                continue
            cur_object_id += 1
            cur_label = LABELS[choice]
            cur_pose = 0
            print(f"[new] object_id={cur_object_id} label={cur_label} — SPACE to save poses")

        elif key == ord(" "):
            if cur_label is None:
                print("[refuse] press [n] to start an object first")
                continue
            ok, why = saveable(background, contour, area)
            if not ok:
                print(f"[refuse] not saved: {why}")
                continue
            image_id = f"{next_img:05d}"
            path = config.RAW_DIR / f"{image_id}.jpg"
            cv2.imwrite(str(path), frame)
            row = {
                "image_id": image_id,
                "label": cur_label,
                "object_id": str(cur_object_id),
                "pose_index": str(cur_pose),
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "contour_area": str(int(area)),
            }
            rows.append(row)
            write_manifest(rows)
            last_saved = (row, path)
            print(f"[save] {image_id}  {cur_label} obj#{cur_object_id} pose{cur_pose} area={int(area)}")
            next_img += 1
            cur_pose += 1

        elif key == ord("u"):
            if last_saved is None:
                print("[undo] nothing to undo")
                continue
            row, path = last_saved
            if rows and rows[-1] is row:
                rows.pop()
                write_manifest(rows)
            if path.exists():
                path.unlink()
            next_img -= 1
            cur_pose = max(0, cur_pose - 1)
            print(f"[undo] removed {row['image_id']}")
            last_saved = None

    grabber.stop()
    cv2.destroyAllWindows()
    print_summary(rows)


if __name__ == "__main__":
    main()
