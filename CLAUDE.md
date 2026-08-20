# Waste Sorter — 48hr hackathon prototype

## Hardware (arrives Day 2)
Pi 4 4GB (Bookworm 64-bit, console mode), USB webcam 25cm top-down,
2x MG90S servos via PCA9685, LJ12A3-4-Z/BX inductive sensor (NPN NO, 12V,
mounted flush in the ramp surface), 2x FC-51 IR modules.
Servos run on a SEPARATE 5V 3A supply. Never the Pi's 5V rail.

## Physical flow
Object slides down a 35 degree ramp, passing over the inductive sensor,
and comes to rest on a flat inspection tray. The tray floor is a servo
trapdoor (GATE). Below is a rotating chute (CHUTE) that presets to one of
four bins BEFORE the gate opens. Decide first, then release.

## Non-negotiable invariants
- The CHUTE never moves while the GATE is open. Assert this in code.
- Any fault, timeout, or low confidence routes to the REJECT bin. Never guess.
- Every state in the state machine has a timeout leading to FAULT.
- The dashboard is P2. A dashboard failure must NEVER stop the sorting loop.

## Software constraints
- gpiozero with the lgpio backend. RPi.GPIO is broken on Bookworm.
- No YOLO. No neural network training. scikit-learn on handcrafted features.
- classifier.predict(image) -> {"plastic": float, "metal": float,
  "organic": float}. Keep this signature stable; we may swap the internals
  for MobileNetV2 embeddings later.
- Train/test splits use GroupKFold on object_id. NEVER a random split.
- main.py must run fully with --sim (no camera, no GPIO).
- All hardware access goes through a mock/real backend switch in config.py.

## Style
Small files, obvious procedural code, minimal abstraction, generous
comments on anything non-obvious. We will be debugging this at 2am while
exhausted. Prefer 20 boring lines over 5 clever ones.
