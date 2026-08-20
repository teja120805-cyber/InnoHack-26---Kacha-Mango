"""
sensors.py — IR presence + inductive metal, behind a mock/real switch.

make_sensors() picks the backend from config.MOCK_HARDWARE. The gpiozero import
lives INSIDE RealSensors.__init__, so this file imports cleanly on a laptop with
no GPIO libraries installed.

The metal reading needs latching: the inductive sensor fires only for the brief
moment the object slides over it on the ramp, long before it reaches the
inspection tray. So we open a window at detection (latch_metal_start) and ask
for the OR of everything seen during the slide (latch_metal_result).

Interface (both backends):
  read_ir() -> bool          object present on the tray
  read_metal() -> bool       instantaneous inductive reading
  latch_metal_start()        begin the slide window
  latch_metal_result() -> bool   was metal seen anywhere in the window
  cleanup()
"""
import config


class MockSensors:
    """Scripted/driven sensors for --sim. main sets values via set_ir/set_metal;
    no GPIO, no hardware, no imports beyond config."""

    def __init__(self):
        self._ir = False
        self._metal = False
        self._metal_latched = False

    # -- sim drivers (called by main) --
    def set_ir(self, value):
        self._ir = bool(value)

    def set_metal(self, value):
        self._metal = bool(value)
        if value:
            self._metal_latched = True  # window OR-accumulates, like the real one

    # -- interface --
    def read_ir(self):
        return self._ir

    def read_metal(self):
        return self._metal

    def latch_metal_start(self):
        self._metal_latched = False

    def latch_metal_result(self):
        return self._metal_latched

    def cleanup(self):
        pass


class RealSensors:
    """gpiozero backend for the Pi. Imported ONLY when MOCK_HARDWARE is False."""

    def __init__(self):
        # Guarded import: never touched on the laptop path.
        from gpiozero import Button

        # FC-51 IR and LJ12A3 NPN-NO both pull the line accordingly; bounce_time
        # debounces contact/electrical noise. pull_up choice depends on wiring —
        # revisit on Day 2 once the sensors are on the bench.
        self.ir = Button(config.PIN_IR_ENTRY, pull_up=True, bounce_time=config.SENSOR_DEBOUNCE_S)
        self.metal = Button(config.PIN_METAL, pull_up=True, bounce_time=config.SENSOR_DEBOUNCE_S)
        self._metal_latched = False
        # Latch on the edge so a fast slide-over is never missed by polling.
        self.metal.when_pressed = self._on_metal

    def _on_metal(self):
        self._metal_latched = True

    def read_ir(self):
        return bool(self.ir.is_pressed)

    def read_metal(self):
        return bool(self.metal.is_pressed)

    def latch_metal_start(self):
        self._metal_latched = False

    def latch_metal_result(self):
        return self._metal_latched or self.read_metal()

    def cleanup(self):
        self.ir.close()
        self.metal.close()


def make_sensors():
    if config.MOCK_HARDWARE:
        return MockSensors()
    return RealSensors()
