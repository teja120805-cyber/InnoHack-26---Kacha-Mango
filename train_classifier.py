"""
train_classifier.py — offline training on the captured dataset.

Reads data/manifest.csv, segments + extracts features for every image, then
evaluates with GroupKFold on object_id (NEVER a random split) so every fold is
tested on physical objects it has never seen. Random splits leak poses of the
same bottle across train/test and turn the accuracy number into a lie.

Compares LogisticRegression vs RandomForest, prints per-fold accuracy, mean
accuracy, a confusion matrix and the model's coefficients/importances, then
saves the winner (refit on all data) to models/classifier.joblib.

Run:  python train_classifier.py
"""
import csv

import cv2
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
import vision


def make_logreg():
    # scaling matters here — features range from 0-1 fractions up to raw variances
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def make_rf():
    return make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=200, random_state=0))


def load_dataset():
    """Return (X, y, groups) built from the manifest. Skips images that fail
    to segment, warning for each so a bad row can't silently vanish."""
    if not config.MANIFEST_CSV.exists():
        raise SystemExit(f"no manifest at {config.MANIFEST_CSV} — run capture_dataset.py first")
    vision.load_background()
    X, y, groups = [], [], []
    with open(config.MANIFEST_CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        path = config.RAW_DIR / f"{r['image_id']}.jpg"
        frame = cv2.imread(str(path))
        if frame is None:
            print(f"[warn] missing image {path} — skipped")
            continue
        mask, contour, area = vision.segment(frame)
        if contour is None:
            print(f"[warn] {r['image_id']} ({r['label']}) did not segment — skipped")
            continue
        X.append(vision.extract_features(frame, mask, contour))
        y.append(r["label"])
        groups.append(r["object_id"])
    if not X:
        raise SystemExit("no usable images — check background/segmentation")
    return np.array(X, dtype=np.float32), np.array(y), np.array(groups)


def print_cm(cm):
    print("    confusion matrix (rows=true, cols=pred):")
    header = "            " + "".join(f"{c[:7]:>9}" for c in config.CLASSES)
    print(header)
    for i, c in enumerate(config.CLASSES):
        print(f"    {c:>8}" + "".join(f"{cm[i][j]:>9}" for j in range(len(config.CLASSES))))


def evaluate(name, make_estimator, X, y, groups, n_splits):
    print(f"\n--- {name} ---")
    gkf = GroupKFold(n_splits=n_splits)
    accs, yt, yp = [], [], []
    for i, (tr, te) in enumerate(gkf.split(X, y, groups)):
        est = make_estimator()
        est.fit(X[tr], y[tr])
        pred = est.predict(X[te])
        acc = accuracy_score(y[te], pred)
        accs.append(acc)
        yt += list(y[te]); yp += list(pred)
        print(f"  fold {i + 1}: acc={acc:.3f}  (test objects={len(set(groups[te]))}, n={len(te)})")
    mean = float(np.mean(accs))
    print(f"  mean accuracy = {mean:.3f}")
    print_cm(confusion_matrix(yt, yp, labels=config.CLASSES))
    return mean


def print_weights(name, est):
    print(f"\n--- {name} feature weights ---")
    clf = est[-1]
    if hasattr(clf, "coef_"):
        for ci, cls in enumerate(clf.classes_):
            pairs = sorted(zip(vision.FEATURE_NAMES, clf.coef_[ci]), key=lambda p: -abs(p[1]))
            top = ", ".join(f"{n}={w:+.2f}" for n, w in pairs[:6])
            print(f"  {cls:>8}: {top}")
    elif hasattr(clf, "feature_importances_"):
        pairs = sorted(zip(vision.FEATURE_NAMES, clf.feature_importances_), key=lambda p: -p[1])
        print("  " + ", ".join(f"{n}={w:.3f}" for n, w in pairs[:8]))


def main():
    X, y, groups = load_dataset()
    n_groups = len(set(groups))
    print(f"loaded {len(X)} images, {n_groups} distinct objects, classes={sorted(set(y))}")

    if n_groups < 2:
        print("[warn] need >=2 distinct objects for GroupKFold — training on all data, no CV")
        winner_name, make_winner = "logreg", make_logreg
    else:
        n_splits = min(5, n_groups)
        if n_splits < 5:
            print(f"[warn] only {n_groups} objects -> GroupKFold n_splits={n_splits}")
        results = {
            "logreg": (evaluate("LogisticRegression", make_logreg, X, y, groups, n_splits), make_logreg),
            "rf": (evaluate("RandomForest", make_rf, X, y, groups, n_splits), make_rf),
        }
        winner_name = max(results, key=lambda k: results[k][0])
        make_winner = results[winner_name][1]
        print(f"\nwinner: {winner_name} (mean acc {results[winner_name][0]:.3f})")

    # refit the winner on ALL data and persist it with feature/class metadata
    model = make_winner()
    model.fit(X, y)
    print_weights(winner_name, model)
    joblib.dump(
        {"model": model, "feature_names": vision.FEATURE_NAMES, "classes": list(model.classes_)},
        config.MODEL_PATH,
    )
    print(f"\nsaved {winner_name} -> {config.MODEL_PATH}  (classes={list(model.classes_)})")


if __name__ == "__main__":
    main()
