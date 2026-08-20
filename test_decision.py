"""
test_decision.py — plain-assert tests for the fusion layer. No pytest.

Run:  python test_decision.py
Exits non-zero if anything fails, and prints a pass/fail summary line.
"""
import sys

import config
from decision import fuse

_results = []


def check(name, cond):
    _results.append(bool(cond))
    print(f"  {'PASS' if cond else 'FAIL'}  {name}")


# 1. metal_flag True overrides a confident CV plastic prediction
r = fuse({"plastic": 0.90, "metal": 0.05, "organic": 0.05},
         metal_flag=True, ir_present=True, contour_found=True)
check("metal sensor overrides confident CV plastic",
      r.label == "METAL" and r.source == "SENSOR" and r.confidence == 0.99)
check("sensor override records CV disagreement (cv_agreed False)", r.cv_agreed is False)

# ...and agreement is recorded when CV also thought metal
r = fuse({"plastic": 0.1, "metal": 0.8, "organic": 0.1},
         metal_flag=True, ir_present=True, contour_found=True)
check("sensor override records CV agreement (cv_agreed True)", r.cv_agreed is True)

# 2. metal suppression renormalises when metal_flag is False.
# raw argmax is plastic (not metal, so no conflict). metal=0.3 is suppressed;
# plastic 0.5/0.7=0.714 clears CONF_HIGH after renorm even though it was <0.70 raw.
r = fuse({"plastic": 0.5, "metal": 0.3, "organic": 0.2},
         metal_flag=False, ir_present=True, contour_found=True)
check("metal suppressed + renormalised -> confident PLASTIC via CV",
      r.label == "PLASTIC" and r.source == "CV")

# 7. probabilities sum to 1.0 after renormalisation.
# only two classes remain, so top1 + top2 == 1.0, i.e. 2*conf - margin == 1.0
check("renormalised probabilities sum to 1.0",
      abs((2 * r.confidence - r.margin) - 1.0) < 1e-9)

# 3. confidence above CONF_LOW but margin below MARGIN_LOW falls to UNKNOWN.
# plastic 0.56 / organic 0.44 -> top1 0.56 (>= CONF_LOW) but margin 0.12 (< MARGIN_LOW)
r = fuse({"plastic": 0.56, "metal": 0.0, "organic": 0.44},
         metal_flag=False, ir_present=True, contour_found=True)
check("high-ish confidence but low margin -> UNKNOWN/REJECT",
      r.label == "UNKNOWN" and r.source == "REJECT")
assert config.MARGIN_LOW > 0.12  # sanity: the case really is below the gate

# 4. the foil-wrapper conflict case: CV screams metal, sensor says no.
r = fuse({"plastic": 0.15, "metal": 0.80, "organic": 0.05},
         metal_flag=False, ir_present=True, contour_found=True)
check("foil wrapper conflict -> UNKNOWN/REJECT",
      r.label == "UNKNOWN" and r.source == "REJECT")
check("conflict reason mentions sensor disagreement",
      "sensor disagreed" in r.reason)

# 5. ir_present False short-circuits to FAULT
r = fuse({"plastic": 0.9, "metal": 0.05, "organic": 0.05},
         metal_flag=False, ir_present=False, contour_found=True)
check("ir_present False -> FAULT", r.label == "UNKNOWN" and r.source == "FAULT")

# 6. contour_found False short-circuits to FAULT
r = fuse({"plastic": 0.9, "metal": 0.05, "organic": 0.05},
         metal_flag=False, ir_present=True, contour_found=False)
check("contour_found False -> FAULT", r.label == "UNKNOWN" and r.source == "FAULT")

# extra: a clean confident organic goes through as CV
r = fuse({"plastic": 0.05, "metal": 0.05, "organic": 0.90},
         metal_flag=False, ir_present=True, contour_found=True)
check("confident organic -> ORGANIC via CV", r.label == "ORGANIC" and r.source == "CV")

passed = sum(_results)
total = len(_results)
print(f"\n{passed}/{total} checks passed — {'ALL PASS' if passed == total else 'FAILURES PRESENT'}")
sys.exit(0 if passed == total else 1)
