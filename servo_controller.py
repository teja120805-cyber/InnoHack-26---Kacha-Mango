"""
servo_controller.py — GATE (trapdoor) + CHUTE (rotating bin selector), behind a
mock/real switch. make_servos() picks the backend from config.MOCK_HARDWARE.

SAFETY INVARIANT (from CLAUDE.md): the chute NEVER moves while the gate is open.
It is asserted in code, not just documented:
  - chute_to() raises if the gate is not CLOSED
  - gate_open() raises if the chute is mid-move
Decide first, preset the chute, THEN release. The sort_to() sequence enforces
the whole order.

The base class owns the sequencing, the invariants, and dashboard state; the
subclasses only implement the low-level "make the servo do X" primitives. The
PCA9685 import lives inside RealServos so this file imports on a laptop.
"""
import time

import config
import state


class _ServoBase:
    def __init__(self):
        self.gate = "CLOSED"        # CLOSED | OPEN
        self.chute = "REJECT"       # one of config.CHUTE_ORDER
        self.chute_moving = False
        self._reflect()

    # -- dashboard mirror (best-effort; never let it break motion) --
    def _reflect(self):
        try:
            state.update("servo", gate=self.gate, chute=self.chute, moving=self.chute_moving)
        except Exception:
            pass

    # -- primitives implemented by subclasses --
    def _apply_gate(self, target):   raise NotImplementedError
    def _apply_chute(self, label):   raise NotImplementedError
    def _detach_gate(self):          raise NotImplementedError
    def _detach_chute(self):         raise NotImplementedError

    # -- guarded operations --
    def gate_open(self):
        if self.chute_moving:
            raise RuntimeError("INVARIANT VIOLATION: gate_open() while chute is moving")
        self._apply_gate("OPEN")
        self.gate = "OPEN"
        self._reflect()

    def gate_close(self):
        self._apply_gate("CLOSED")
        self.gate = "CLOSED"
        self._reflect()

    def chute_to(self, label):
        if self.gate != "CLOSED":
            raise RuntimeError("INVARIANT VIOLATION: chute_to() while gate is not CLOSED")
        # settle dwell scales with how many bins we travel
        steps = abs(config.CHUTE_ORDER.index(label) - config.CHUTE_ORDER.index(self.chute))
        self.chute_moving = True
        self._reflect()
        self._apply_chute(label)
        time.sleep(config.CHUTE_SETTLE_BASE_S + steps * config.CHUTE_SETTLE_PER_BIN_S)
        self.chute = label
        self.chute_moving = False
        self._reflect()
        return steps

    def home(self):
        self.gate_close()          # safe: closing the gate is always allowed
        self.chute_to("REJECT")

    def detach_all(self):
        self._detach_gate()
        self._detach_chute()

    def sort_to(self, label):
        """Full release sequence with the invariant enforced at every step:
        preset chute (gate closed) -> settle -> detach chute -> open gate ->
        dwell -> close gate -> recover -> detach gate."""
        assert self.gate == "CLOSED", "gate must be CLOSED before presetting the chute"
        self.chute_to(label)       # asserts gate closed, dwell scales w/ travel
        self._detach_chute()       # relax holding torque before the gate opens
        self.gate_open()           # asserts chute not moving
        time.sleep(config.GATE_OPEN_DWELL_S)
        self.gate_close()
        time.sleep(config.GATE_RECOVER_S)
        self._detach_gate()


class MockServos(_ServoBase):
    """Prints what it would do, with realistic timing (the base class sleeps)."""

    def _apply_gate(self, target):
        print(f"[servo] gate -> {target}")
        time.sleep(config.GATE_MOVE_S)

    def _apply_chute(self, label):
        print(f"[servo] chute -> {label}")

    def _detach_gate(self):
        print("[servo] gate detached (torque off)")

    def _detach_chute(self):
        print("[servo] chute detached (torque off)")


class RealServos(_ServoBase):
    """PCA9685 backend for the Pi. Imported ONLY when MOCK_HARDWARE is False.
    Needs the TODO angles in config filled in before it can actually run."""

    def __init__(self):
        # Guarded imports: never touched on the laptop path.
        from board import SCL, SDA
        import busio
        from adafruit_pca9685 import PCA9685
        from adafruit_motor import servo

        i2c = busio.I2C(SCL, SDA)
        self._pca = PCA9685(i2c)
        self._pca.frequency = 50
        self._gate = servo.Servo(self._pca.channels[config.SERVO_GATE_CHANNEL])
        self._chute = servo.Servo(self._pca.channels[config.SERVO_CHUTE_CHANNEL])
        super().__init__()

    def _apply_gate(self, target):
        self._gate.angle = config.GATE_OPEN_ANGLE if target == "OPEN" else config.GATE_CLOSED_ANGLE
        time.sleep(config.GATE_MOVE_S)

    def _apply_chute(self, label):
        self._chute.angle = config.CHUTE_ANGLES[label]

    def _detach_gate(self):
        self._pca.channels[config.SERVO_GATE_CHANNEL].duty_cycle = 0

    def _detach_chute(self):
        self._pca.channels[config.SERVO_CHUTE_CHANNEL].duty_cycle = 0


def make_servos():
    if config.MOCK_HARDWARE:
        return MockServos()
    return RealServos()
