"""PTZ head state. VISCA units are the controller's integers; degrees drive the lens."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass

import numpy as np

# PTZOptics-style scale: 2448 VISCA units span the 170 degree pan stop.
UNITS_PER_DEG = 2448.0 / 170.0
PAN_LIMIT_UNITS = 2448.0
TILT_MIN_UNITS = -30.0 * UNITS_PER_DEG
TILT_MAX_UNITS = 90.0 * UNITS_PER_DEG
ZOOM_MAX = 67_108_864
FOCUS_MAX = 1770
ZOOM_INQUIRY_MAX = 0x4000

# Rear-hall mount. The PTZ sits 0.4 m directly above the wide camera.
WIDE_EYE = np.array([0.0, 4.2, 20.5], dtype=np.float32)
PTZ_EYE = np.array([0.0, 4.6, 20.5], dtype=np.float32)
PTZ_HOME_TARGET = np.array([0.0, 2.05, 3.2], dtype=np.float32)
WIDE_TARGET = np.array([0.0, 2.15, 4.0], dtype=np.float32)
WIDE_HFOV = 100.0

_HOME_OFFSET = PTZ_HOME_TARGET - PTZ_EYE
_HOME_YAW = math.atan2(float(_HOME_OFFSET[0]), -float(_HOME_OFFSET[2]))
_HOME_PITCH = math.asin(max(-1.0, min(1.0, float(_HOME_OFFSET[1] / np.linalg.norm(_HOME_OFFSET)))))


def speed_to_deg_per_sec(speed: int) -> float:
    """Map a VISCA speed byte onto degrees per second. 24 is the top of the real range."""
    clamped = max(0, min(int(speed), 24))
    return (clamped / 24.0) * 80.0


def units_per_sec(speed: int) -> float:
    return speed_to_deg_per_sec(speed) * UNITS_PER_DEG


def zoom_units_per_sec(speed: int) -> float:
    """Speed 2 crosses the zoom range in about 8 seconds. Speed 7 is quicker."""
    clamped = max(0, min(int(speed), 7))
    if clamped == 0:
        return 0.0
    seconds = 8.0 * (2.0 / clamped)
    return ZOOM_MAX / seconds


def focus_units_per_sec(speed: int) -> float:
    clamped = max(0, min(int(speed), 7))
    if clamped == 0:
        return 0.0
    return FOCUS_MAX / (6.0 * (2.0 / clamped))


def zoom_to_hfov(zoom: float) -> float:
    """Logarithmic optical zoom from about 63 degrees down to 2.5."""
    t = max(0.0, min(1.0, zoom / ZOOM_MAX))
    log_fov = math.log(63.0) + (math.log(2.5) - math.log(63.0)) * t
    return math.exp(log_fov)


def meters_to_focus(distance_m: float) -> int:
    t = (distance_m - 2.0) / (30.0 - 2.0)
    t = max(0.0, min(1.0, t))
    return int(round(t * FOCUS_MAX))


def aim_direction(pan_deg: float, tilt_deg: float) -> np.ndarray:
    """World direction for a pan/tilt offset from the stage-framed home pose."""
    yaw = _HOME_YAW + math.radians(pan_deg)
    pitch = _HOME_PITCH + math.radians(tilt_deg)
    pitch = max(-math.pi / 2 + 0.01, min(math.pi / 2 - 0.01, pitch))
    cp = math.cos(pitch)
    return np.array(
        [math.sin(yaw) * cp, math.sin(pitch), -math.cos(yaw) * cp],
        dtype=np.float32,
    )


@dataclass(frozen=True)
class Inquiry:
    """Integers a VISCA inquiry reports. Zoom is the 16-bit inquiry scale."""

    pan: int
    tilt: int
    zoom: int
    focus: int
    focus_auto: bool
    power: bool
    flip_h: bool
    flip_v: bool
    brightness: int
    contrast: int
    wb_mode: int
    color_temp: int
    backlight: bool


@dataclass
class PtzView:
    pan_deg: float
    tilt_deg: float
    hfov: float
    forward: np.ndarray
    eye: np.ndarray
    power: bool
    flip_h: bool
    flip_v: bool
    brightness: float
    contrast: float
    gain: float
    wb: tuple[float, float, float]
    blur: float


class PtzState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.pan_units = 0.0
        self.tilt_units = 0.0
        self.zoom = 0
        self.focus = meters_to_focus(12.0)
        self.focus_auto = True
        self.power = True
        self.flip_h = False
        self.flip_v = False
        self.brightness = 128
        self.contrast = 128
        self.gain = 0
        self.wb = (1.0, 1.0, 1.0)
        self.wb_mode = 0
        self.color_temp = 28
        self.backlight = False
        self.mode = "idle"
        self.pan_rate = 0.0
        self.tilt_rate = 0.0
        self.zoom_rate = 0.0
        self.focus_rate = 0.0
        self.goto_pan: float | None = None
        self.goto_tilt: float | None = None
        self.goto_zoom: float | None = None
        self.goto_pan_rate = units_per_sec(12)
        self.goto_tilt_rate = units_per_sec(12)
        self.goto_zoom_rate = zoom_units_per_sec(4)
        self.recall_speed = 12
        self.presets: list[tuple[int, int, int] | None] = [None] * 128
        self.subject_m = 12.0
        self.blur = 0.0

    def _clamp_axes(self) -> None:
        self.pan_units = max(-PAN_LIMIT_UNITS, min(PAN_LIMIT_UNITS, self.pan_units))
        self.tilt_units = max(TILT_MIN_UNITS, min(TILT_MAX_UNITS, self.tilt_units))

    @property
    def pan_deg(self) -> float:
        return self.pan_units / UNITS_PER_DEG

    @property
    def tilt_deg(self) -> float:
        return self.tilt_units / UNITS_PER_DEG

    def snapshot(self) -> PtzView:
        with self._lock:
            pan_deg = self.pan_units / UNITS_PER_DEG
            tilt_deg = self.tilt_units / UNITS_PER_DEG
            return PtzView(
                pan_deg=pan_deg,
                tilt_deg=tilt_deg,
                hfov=zoom_to_hfov(self.zoom),
                forward=aim_direction(pan_deg, tilt_deg),
                eye=PTZ_EYE,
                power=self.power,
                flip_h=self.flip_h,
                flip_v=self.flip_v,
                brightness=self.brightness / 128.0,
                contrast=self.contrast / 128.0,
                gain=1.0 + self.gain / 255.0,
                wb=self.wb,
                blur=self.blur,
            )

    def forward(self) -> np.ndarray:
        with self._lock:
            return aim_direction(self.pan_units / UNITS_PER_DEG, self.tilt_units / UNITS_PER_DEG)

    def pan_drive(self, pan_sign: int, tilt_sign: int, pan_speed: int, tilt_speed: int) -> None:
        with self._lock:
            self.mode = "drive"
            self.goto_pan = None
            self.goto_tilt = None
            self.pan_rate = pan_sign * units_per_sec(pan_speed)
            self.tilt_rate = tilt_sign * units_per_sec(tilt_speed)

    def pan_stop(self) -> None:
        with self._lock:
            self.mode = "idle"
            self.pan_rate = 0.0
            self.tilt_rate = 0.0
            self.goto_pan = None
            self.goto_tilt = None

    def goto_abs(self, pan_units: float, tilt_units: float, pan_speed: int, tilt_speed: int) -> None:
        with self._lock:
            self.mode = "goto"
            self.pan_rate = 0.0
            self.tilt_rate = 0.0
            self.goto_pan = max(-PAN_LIMIT_UNITS, min(PAN_LIMIT_UNITS, pan_units))
            self.goto_tilt = max(TILT_MIN_UNITS, min(TILT_MAX_UNITS, tilt_units))
            self.goto_pan_rate = max(units_per_sec(pan_speed), units_per_sec(1))
            self.goto_tilt_rate = max(units_per_sec(tilt_speed), units_per_sec(1))
            self._release_if_arrived()

    def goto_home(self, zoom: bool) -> None:
        with self._lock:
            self.mode = "goto"
            self.pan_rate = 0.0
            self.tilt_rate = 0.0
            self.zoom_rate = 0.0
            self.goto_pan = 0.0
            self.goto_tilt = 0.0
            self.goto_pan_rate = units_per_sec(self.recall_speed)
            self.goto_tilt_rate = units_per_sec(self.recall_speed)
            if zoom:
                self.goto_zoom = 0.0
                self.goto_zoom_rate = zoom_units_per_sec(4)
            else:
                self.goto_zoom = None
            self._release_if_arrived()

    def zoom_drive(self, direction: int, speed: int) -> None:
        """direction +1 tele, -1 wide, 0 stop."""
        with self._lock:
            self.goto_zoom = None
            self.zoom_rate = direction * zoom_units_per_sec(speed)

    def zoom_direct(self, value: int) -> None:
        with self._lock:
            self.zoom_rate = 0.0
            self.goto_zoom = None
            self.zoom = max(0, min(ZOOM_MAX, int(value)))

    def focus_drive(self, direction: int, speed: int) -> None:
        with self._lock:
            self.focus_auto = False
            self.focus_rate = direction * focus_units_per_sec(speed)

    def focus_direct(self, value: int) -> None:
        with self._lock:
            self.focus_auto = False
            self.focus_rate = 0.0
            self.focus = max(0, min(FOCUS_MAX, int(value)))

    def focus_stop(self) -> None:
        with self._lock:
            self.focus_rate = 0.0

    def set_focus_auto(self, auto: bool | None) -> None:
        with self._lock:
            if auto is None:
                self.focus_auto = not self.focus_auto
            else:
                self.focus_auto = auto
            if self.focus_auto:
                self.focus_rate = 0.0

    def set_power(self, on: bool) -> None:
        with self._lock:
            self.power = on

    def set_flip(self, horizontal: bool | None = None, vertical: bool | None = None) -> None:
        with self._lock:
            if horizontal is not None:
                self.flip_h = horizontal
            if vertical is not None:
                self.flip_v = vertical

    def set_image(self, brightness: int | None = None, contrast: int | None = None, gain: int | None = None) -> None:
        with self._lock:
            if brightness is not None:
                self.brightness = max(0, min(255, int(brightness)))
            if contrast is not None:
                self.contrast = max(0, min(255, int(contrast)))
            if gain is not None:
                self.gain = max(0, min(255, int(gain)))

    def bump_image(self, name: str, delta: int) -> None:
        with self._lock:
            current = getattr(self, name)
            setattr(self, name, max(0, min(255, int(current) + delta)))

    def set_wb(self, tint: tuple[float, float, float], mode: int | None = None) -> None:
        with self._lock:
            self.wb = tint
            if mode is not None:
                self.wb_mode = mode

    def set_backlight(self, on: bool) -> None:
        with self._lock:
            self.backlight = on

    def set_color_temp(self, value: int) -> None:
        with self._lock:
            self._apply_color_temp(value)

    def bump_color_temp(self, delta: int) -> None:
        with self._lock:
            self._apply_color_temp(self.color_temp + delta)

    def _apply_color_temp(self, value: int) -> None:
        self.color_temp = max(0, min(55, int(value)))
        self.wb_mode = 0x20
        t = self.color_temp / 55.0
        self.wb = (1.08 - 0.18 * t, 1.0, 0.90 + 0.16 * t)

    def set_recall_speed(self, speed: int) -> None:
        with self._lock:
            self.recall_speed = max(1, min(24, int(speed)))

    def preset_set(self, number: int) -> None:
        with self._lock:
            if 0 <= number <= 127:
                self.presets[number] = (
                    int(round(self.pan_units)),
                    int(round(self.tilt_units)),
                    int(self.zoom),
                )

    def preset_reset(self, number: int) -> None:
        with self._lock:
            if 0 <= number <= 127:
                self.presets[number] = None

    def preset_recall(self, number: int) -> bool:
        with self._lock:
            if not 0 <= number <= 127:
                return False
            stored = self.presets[number]
            if stored is None:
                return False
            pan, tilt, zoom = stored
            self.mode = "goto"
            self.pan_rate = 0.0
            self.tilt_rate = 0.0
            self.zoom_rate = 0.0
            self.goto_pan = float(pan)
            self.goto_tilt = float(tilt)
            self.goto_zoom = float(zoom)
            self.goto_pan_rate = units_per_sec(self.recall_speed)
            self.goto_tilt_rate = units_per_sec(self.recall_speed)
            self.goto_zoom_rate = zoom_units_per_sec(4)
            self._release_if_arrived()
            return True

    def motion_active(self) -> bool:
        """True while a commanded move still has pan, tilt, or zoom left to travel."""
        with self._lock:
            return self.mode == "goto"

    def _release_if_arrived(self) -> None:
        """Drop a goto that is already on its target so completion is not deferred."""
        if not (
            self._at_target(self.pan_units, self.goto_pan)
            and self._at_target(self.tilt_units, self.goto_tilt)
            and self._at_target(float(self.zoom), self.goto_zoom)
        ):
            return
        if self.goto_pan is not None:
            self.pan_units = self.goto_pan
        if self.goto_tilt is not None:
            self.tilt_units = self.goto_tilt
        if self.goto_zoom is not None:
            self.zoom = int(round(self.goto_zoom))
        self.mode = "idle"
        self.goto_pan = None
        self.goto_tilt = None
        self.goto_zoom = None

    @staticmethod
    def _at_target(current: float, target: float | None) -> bool:
        return target is None or abs(current - target) <= 0.5

    def update(self, dt: float, subject_distance: float | None = None) -> None:
        with self._lock:
            if subject_distance is not None:
                self.subject_m = subject_distance
            self._integrate(dt)
            self._update_blur()

    def _step(self, current: float, target: float, rate: float, dt: float) -> tuple[float, bool]:
        delta = target - current
        step = abs(rate) * dt
        if abs(delta) <= step:
            return target, True
        return current + math.copysign(step, delta), False

    def _integrate(self, dt: float) -> None:
        if self.mode == "drive":
            self.pan_units += self.pan_rate * dt
            self.tilt_units += self.tilt_rate * dt
        elif self.mode == "goto":
            pan_done = True
            tilt_done = True
            zoom_done = True
            if self.goto_pan is not None:
                self.pan_units, pan_done = self._step(self.pan_units, self.goto_pan, self.goto_pan_rate, dt)
            if self.goto_tilt is not None:
                self.tilt_units, tilt_done = self._step(self.tilt_units, self.goto_tilt, self.goto_tilt_rate, dt)
            if self.goto_zoom is not None:
                self.zoom, arrived = self._step(float(self.zoom), self.goto_zoom, self.goto_zoom_rate, dt)
                self.zoom = int(round(self.zoom))
                zoom_done = arrived
            if pan_done and tilt_done and zoom_done:
                self.mode = "idle"
                self.goto_pan = None
                self.goto_tilt = None
                self.goto_zoom = None

        self._clamp_axes()

        if self.zoom_rate:
            self.zoom = int(round(max(0, min(ZOOM_MAX, self.zoom + self.zoom_rate * dt))))

        if self.focus_auto:
            target = meters_to_focus(self.subject_m)
            updated, _ = self._step(float(self.focus), float(target), 900.0, dt)
            self.focus = int(round(updated))
        elif self.focus_rate:
            self.focus = int(round(max(0, min(FOCUS_MAX, self.focus + self.focus_rate * dt))))
        self.focus = max(0, min(FOCUS_MAX, self.focus))

    def _update_blur(self) -> None:
        target = meters_to_focus(self.subject_m)
        err = abs(self.focus - target) / FOCUS_MAX
        if err < 0.08:
            self.blur = 0.0
        else:
            self.blur = min(1.0, (err - 0.08) / 0.45)

    def inquiry(self) -> Inquiry:
        with self._lock:
            if self.zoom <= 0:
                zoom = 0
            else:
                zoom = min(ZOOM_INQUIRY_MAX, int(self.zoom * ZOOM_INQUIRY_MAX / ZOOM_MAX))
            return Inquiry(
                pan=int(round(self.pan_units)),
                tilt=int(round(self.tilt_units)),
                zoom=zoom,
                focus=int(self.focus),
                focus_auto=self.focus_auto,
                power=self.power,
                flip_h=self.flip_h,
                flip_v=self.flip_v,
                brightness=self.brightness,
                contrast=self.contrast,
                wb_mode=self.wb_mode,
                color_temp=self.color_temp,
                backlight=self.backlight,
            )

    def inquiry_pan_tilt(self) -> tuple[int, int]:
        with self._lock:
            return int(round(self.pan_units)), int(round(self.tilt_units))

    def inquiry_zoom(self) -> int:
        """16-bit scaled position. The lens itself keeps the full 26-bit zoom value."""
        with self._lock:
            if self.zoom <= 0:
                return 0
            return min(ZOOM_INQUIRY_MAX, int(self.zoom * ZOOM_INQUIRY_MAX / ZOOM_MAX))

    def inquiry_focus(self) -> int:
        with self._lock:
            return int(self.focus)

    def inquiry_focus_auto(self) -> bool:
        with self._lock:
            return self.focus_auto

    def inquiry_power(self) -> bool:
        with self._lock:
            return self.power
