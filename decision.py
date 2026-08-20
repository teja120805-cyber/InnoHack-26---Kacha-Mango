"""
decision.py — sensor fusion. THE most important logic in the project.

fuse() is a PURE FUNCTION: no hardware, no I/O, no globals. Everything it
needs is passed in, so it is fully testable on a laptop (see test_decision.py).

Guiding invariant from CLAUDE.md: never guess. Any fault, low confidence, or
conflict routes to REJECT. All thresholds come from config.py — never hardcode.

The inductive sensor is ground truth for metal (a physical property beats a
camera every time), so:
  - a POSITIVE reading overrides CV outright, and
  - a NEGATIVE reading is information too: it means "not metal", so we zero the
    metal probability and renormalise the rest.
"""
from dataclasses import dataclass
from typing import Optional

import config


@dataclass
class FusionResult:
    label: str          # PLASTIC | METAL | ORGANIC | UNKNOWN
    confidence: float
    margin: float
    source: str         # SENSOR | CV | CV_LOW | REJECT | FAULT
    reason: str         # short human-readable string for dashboard + logs
    cv_agreed: Optional[bool] = None  # only set on the SENSOR override path


def fuse(cv_probs: dict, metal_flag: bool, ir_present: bool, contour_found: bool) -> FusionResult:
    # STEP 0 — nothing coherent to classify. IR must see an object and the
    # camera must have found a contour, or it's a fault -> REJECT.
    if not ir_present or not contour_found:
        why = "no IR presence" if not ir_present else "no contour found"
        return FusionResult("UNKNOWN", 0.0, 0.0, "FAULT", why)

    # argmax of the RAW (pre-suppression) CV distribution — used by the sensor
    # agreement flag (step 1) and the conflict check (step 4).
    raw_argmax = max(cv_probs, key=cv_probs.get)

    # STEP 1 — SENSOR OVERRIDE. Inductive positive => metal, full stop.
    if metal_flag:
        return FusionResult("METAL", 0.99, 0.0, "SENSOR",
                            "inductive sensor positive",
                            cv_agreed=(raw_argmax == "metal"))

    # STEP 2 — SUPPRESS AND RENORMALISE. Sensor says "not metal", so zero the
    # metal probability and renormalise plastic vs organic to sum to 1.
    p = cv_probs.get("plastic", 0.0)
    o = cv_probs.get("organic", 0.0)
    s = p + o

    # STEP 3 — CONFIDENCE AND MARGIN on the two remaining classes.
    if s <= 0:
        # all probability mass was on metal; nothing left to judge
        result = FusionResult("UNKNOWN", 0.0, 0.0, "REJECT",
                              "no plastic/organic mass after metal suppression")
    else:
        p, o = p / s, o / s
        ordered = sorted({"PLASTIC": p, "ORGANIC": o}.items(), key=lambda kv: -kv[1])
        (label, top1), (_, top2) = ordered
        margin = top1 - top2
        if top1 >= config.CONF_HIGH and margin >= config.MARGIN_HIGH:
            result = FusionResult(label, top1, margin, "CV", f"confident {label.lower()}")
        elif top1 >= config.CONF_LOW and margin >= config.MARGIN_LOW:
            result = FusionResult(label, top1, margin, "CV_LOW", f"tentative {label.lower()}")
        else:
            result = FusionResult("UNKNOWN", top1, margin, "REJECT",
                                  f"below thresholds (top1={top1:.2f}, margin={margin:.2f})")

    # STEP 4 — CONFLICT CASE. CV's top pick was metal but the sensor disagreed.
    # That's a foil wrapper or shiny plastic fooling the camera: never trust it.
    # This overrides any CV/CV_LOW verdict from step 3.
    if raw_argmax == "metal":  # metal_flag is already known False here
        result = FusionResult("UNKNOWN", float(cv_probs.get("metal", 0.0)), 0.0,
                              "REJECT", "CV saw metal, sensor disagreed")

    return result
