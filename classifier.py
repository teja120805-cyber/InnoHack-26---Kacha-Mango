"""
classifier.py — the stable prediction interface the rest of the system calls.

predict(frame, mask, contour) -> {"plastic": p, "metal": p, "organic": p}
with probabilities summing to 1.0.

The model is loaded ONCE at import. If models/classifier.joblib is missing
(e.g. before any training), we log a warning and fall back to a uniform
distribution instead of crashing — this keeps main.py --sim working end to end
before a model exists. The decision layer will treat uniform as low confidence
and route to REJECT, which is the safe behaviour.

The internals (LogisticRegression / RandomForest on handcrafted features) can
be swapped for MobileNetV2 embeddings later without changing this signature.
"""
import joblib

import config
import vision

_MODEL = None
_CLASSES = config.CLASSES  # prediction column order, overwritten on load


def _load():
    global _MODEL, _CLASSES
    if not config.MODEL_PATH.exists():
        print(f"[warn] no model at {config.MODEL_PATH} — predict() returns uniform until trained")
        _MODEL = None
        return
    data = joblib.load(config.MODEL_PATH)
    _MODEL = data["model"]
    _CLASSES = data["classes"]
    print(f"[info] loaded classifier {config.MODEL_PATH} (classes={_CLASSES})")


_load()


def _uniform():
    p = 1.0 / len(config.CLASSES)
    return {c: p for c in config.CLASSES}


def predict(frame, mask, contour):
    """Probabilities over config.CLASSES, always summing to 1.0.
    Returns uniform when there's no model or nothing was segmented."""
    if _MODEL is None or contour is None:
        return _uniform()

    feats = vision.extract_features(frame, mask, contour).reshape(1, -1)
    proba = _MODEL.predict_proba(feats)[0]

    # Map the model's column order onto our canonical class dict. If the model
    # was trained without some class (tiny dataset), it stays 0 then we renorm.
    result = {c: 0.0 for c in config.CLASSES}
    for cls, p in zip(_CLASSES, proba):
        if cls in result:
            result[cls] = float(p)
    total = sum(result.values())
    if total <= 0:
        return _uniform()
    return {c: v / total for c, v in result.items()}
