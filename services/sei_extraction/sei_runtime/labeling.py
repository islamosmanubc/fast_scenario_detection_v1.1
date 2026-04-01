"""Maneuver/event labeling from per-frame telemetry."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from typing import Deque, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class ScenarioThresholds:
    """Configurable thresholds for scenario labeling."""

    enter_yaw_deg_s: float = 8.0
    exit_yaw_deg_s: float = 4.0
    enter_steer_deg: float = 25.0
    exit_steer_deg: float = 10.0
    enter_time_s: float = 0.25
    exit_time_s: float = 0.40
    stop_time_s: float = 0.70
    stop_speed_mps: float = 0.5
    hard_brake_min_speed_mps: float = 2.0
    hard_brake_ax_mps2: float = -1.8
    curve_min_speed_mps: float = 3.0
    curve_steer_deg: float = 6.0
    curve_window_s: float = 2.0
    blinker_off_window_s: float = 2.0


@dataclass
class Telemetry:
    """Frame-aligned telemetry used for labeling."""

    t: float
    speed_mps: float
    steer_deg: float
    ax: float
    ay: float
    heading_unwrap_deg: float
    yaw_rate_deg_s: float
    brake: bool
    bl_left: bool
    bl_right: bool


def unwrap_heading_deg(heading_deg: np.ndarray) -> np.ndarray:
    """Unwrap heading in degrees to avoid 359->0 discontinuity."""
    rad = np.deg2rad(heading_deg.astype(np.float64))
    return np.rad2deg(np.unwrap(rad))


def majority_filter_bool(flags: Sequence[bool], win: int = 9) -> list[bool]:
    """Majority filter for boolean sequences."""
    if win <= 1:
        return list(flags)
    half = win // 2
    out: list[bool] = []
    n = len(flags)
    for i in range(n):
        a = max(0, i - half)
        b = min(n, i + half + 1)
        cnt = sum(1 for v in flags[a:b] if v)
        out.append(cnt >= ((b - a) / 2.0))
    return out


def true_segments(flags: Sequence[bool], min_len: int = 1) -> list[tuple[int, int]]:
    """Return (start, end) segments where flags are True."""
    segs: list[tuple[int, int]] = []
    if not flags:
        return segs
    start: Optional[int] = None
    for i, val in enumerate(flags):
        if val and start is None:
            start = i
        if (not val) and start is not None:
            if i - start >= min_len:
                segs.append((start, i - 1))
            start = None
    if start is not None and len(flags) - start >= min_len:
        segs.append((start, len(flags) - 1))
    return segs


def labels_to_str(labels: Sequence[str]) -> str:
    """Convert labels list to canonical string value."""
    return ",".join(labels) if labels else "normal"


class ScenarioLabeler:
    """Stateful per-frame maneuver labeler."""

    def __init__(self, fps: float, thresholds: Optional[ScenarioThresholds] = None):
        if fps <= 0:
            raise ValueError("fps must be > 0")
        self.fps = float(fps)
        self.cfg = thresholds or ScenarioThresholds()

        # Buffers (~3 seconds)
        self.buf_n = max(1, int(round(3.0 * self.fps)))
        self.bl_left_buf: Deque[bool] = deque(maxlen=self.buf_n)
        self.bl_right_buf: Deque[bool] = deque(maxlen=self.buf_n)
        self.speed_buf: Deque[float] = deque(maxlen=self.buf_n)
        self.steer_buf: Deque[float] = deque(maxlen=self.buf_n)

        # Turn state
        self.turn_state: Optional[str] = None  # "left_turn" | "right_turn"
        self._turn_enter = 0
        self._turn_exit = 0
        self._enter_n = max(1, int(round(self.cfg.enter_time_s * self.fps)))
        self._exit_n = max(1, int(round(self.cfg.exit_time_s * self.fps)))

        # Lane-change state (blinker-based)
        self._lc_state: Optional[str] = None  # "left" | "right"
        self._curve_n = max(1, int(round(self.cfg.curve_window_s * self.fps)))

    def update_buffers(self, tel: Telemetry) -> None:
        """Push current telemetry into rolling buffers."""
        self.speed_buf.append(tel.speed_mps)
        self.bl_left_buf.append(tel.bl_left)
        self.bl_right_buf.append(tel.bl_right)
        self.steer_buf.append(tel.steer_deg)

    def _blinker_off_recent(self, seconds: float) -> bool:
        k = max(1, int(round(seconds * self.fps)))
        if not self.bl_left_buf:
            return True
        a = max(0, len(self.bl_left_buf) - k)
        left = any(list(self.bl_left_buf)[a:])
        right = any(list(self.bl_right_buf)[a:])
        return not (left or right)

    def _lane_change_label(self, tel: Telemetry) -> Optional[str]:
        if self.turn_state is not None:
            self._lc_state = None
            return None

        if tel.bl_left:
            self._lc_state = "left"
            return "lane_change_left"
        if tel.bl_right:
            self._lc_state = "right"
            return "lane_change_right"
        self._lc_state = None
        return None

    def assign_labels(self, tel: Telemetry) -> list[str]:
        """Assign labels for the current frame."""
        labels: list[str] = []

        stop_frames = max(1, int(round(self.cfg.stop_time_s * self.fps)))
        if len(self.speed_buf) >= stop_frames:
            if all(s < self.cfg.stop_speed_mps for s in list(self.speed_buf)[-stop_frames:]):
                labels.append("stop")

        if tel.speed_mps > self.cfg.hard_brake_min_speed_mps and (
            tel.ax < self.cfg.hard_brake_ax_mps2 or tel.brake
        ):
            labels.append("hard_brake")

        turning_now = (
            abs(tel.yaw_rate_deg_s) > self.cfg.enter_yaw_deg_s
            and abs(tel.steer_deg) > self.cfg.enter_steer_deg
            and tel.speed_mps > 1.0
        )
        calm_now = (
            abs(tel.yaw_rate_deg_s) < self.cfg.exit_yaw_deg_s
            and abs(tel.steer_deg) < self.cfg.exit_steer_deg
        )

        if self.turn_state is None:
            self._turn_enter = self._turn_enter + 1 if turning_now else 0
            if self._turn_enter >= self._enter_n:
                sgn = tel.yaw_rate_deg_s if abs(tel.yaw_rate_deg_s) > 1e-3 else tel.steer_deg
                self.turn_state = "right_turn" if sgn > 0 else "left_turn"
                self._turn_exit = 0
        else:
            self._turn_exit = self._turn_exit + 1 if calm_now else 0
            if self._turn_exit >= self._exit_n:
                self.turn_state = None
                self._turn_enter = 0
                self._turn_exit = 0

        if self.turn_state is not None:
            labels.append(self.turn_state)

        lane_change = self._lane_change_label(tel)
        if lane_change:
            labels.append(lane_change)

        if len(self.steer_buf) >= self._curve_n:
            recent = list(self.steer_buf)[-self._curve_n :]
            if (
                tel.speed_mps > self.cfg.curve_min_speed_mps
                and all(abs(s) >= self.cfg.curve_steer_deg for s in recent)
                and self._blinker_off_recent(self.cfg.blinker_off_window_s)
            ):
                labels.append("curved_road")

        return labels

