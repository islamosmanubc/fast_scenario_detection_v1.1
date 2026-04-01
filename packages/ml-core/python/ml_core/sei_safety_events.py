from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .easy_events import EasyEvent
from .sei import NormalizedSeiFrame


def _segments(mask: list[bool], min_frames: int) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    start: int | None = None
    for idx, value in enumerate(mask):
        if value and start is None:
            start = idx
            continue
        if (not value) and start is not None:
            if idx - start >= min_frames:
                out.append((start, idx - 1))
            start = None
    if start is not None and len(mask) - start >= min_frames:
        out.append((start, len(mask) - 1))
    return out


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    if value < low:
        return low
    if value > high:
        return high
    return value


def _severity_from_score(score: float) -> str:
    if score >= 0.95:
        return "critical"
    if score >= 0.85:
        return "high"
    if score >= 0.65:
        return "medium"
    return "low"


def _build_event(
    frames: list[NormalizedSeiFrame],
    event_type: str,
    start_idx: int,
    end_idx: int,
    confidence: float,
    summary: str,
    evidence: dict[str, Any],
) -> EasyEvent:
    start = frames[start_idx]
    end = frames[end_idx]
    score = _clamp(confidence)
    return EasyEvent(
        event_type=event_type,
        start_frame=start.frame_seq_no,
        end_frame=end.frame_seq_no,
        start_time_sec=start.timestamp_sec,
        end_time_sec=end.timestamp_sec,
        confidence=round(score, 3),
        severity=_severity_from_score(score),
        summary=summary,
        tags=[event_type],
        numeric_evidence=evidence,
    )


def _unwrap_heading_deg(values: list[float]) -> list[float]:
    if not values:
        return []
    out = [values[0]]
    offset = 0.0
    for idx in range(1, len(values)):
        prev_raw = values[idx - 1]
        current_raw = values[idx]
        delta = current_raw - prev_raw
        if delta > 180.0:
            offset -= 360.0
        elif delta < -180.0:
            offset += 360.0
        out.append(current_raw + offset)
    return out


@dataclass(frozen=True)
class SpeedingThresholds:
    source_fps: float = 36.0
    min_event_duration_sec: float = 0.5
    min_speed_limit_mps: float = 4.5
    speeding_delta_mps: float = 1.34  # ~= 3 mph
    severe_speeding_delta_mps: float = 4.47  # ~= 10 mph


@dataclass(frozen=True)
class LaneDepartureThresholds:
    source_fps: float = 36.0
    min_event_duration_sec: float = 0.35
    min_speed_mps: float = 4.0
    min_steering_deg: float = 6.0
    max_steering_deg: float = 22.0
    min_lateral_accel_mps2: float = 0.45
    max_lateral_accel_mps2: float = 1.6
    min_heading_delta_deg_per_frame: float = 0.12
    min_total_heading_change_deg: float = 1.4
    max_total_heading_change_deg: float = 14.0
    blinker_grace_sec: float = 0.5
    signaled_min_event_duration_sec: float = 0.8
    signaled_min_speed_mps: float = 4.0
    signaled_min_steering_deg: float = 2.0
    signaled_min_lateral_accel_mps2: float = 0.2
    signaled_min_total_heading_change_deg: float = 0.7
    signaled_max_total_heading_change_deg: float = 14.0
    signaled_motion_start_ratio: float = 0.3
    signaled_motion_end_ratio: float = 0.95


def _signal_direction(frame: NormalizedSeiFrame) -> str | None:
    if frame.blinker_on_left and not frame.blinker_on_right:
        return "left"
    if frame.blinker_on_right and not frame.blinker_on_left:
        return "right"
    return None


def _signal_direction_segments(
    frames: list[NormalizedSeiFrame],
    *,
    min_frames: int,
) -> list[tuple[int, int, str]]:
    out: list[tuple[int, int, str]] = []
    current_direction: str | None = None
    start: int | None = None

    for idx, frame in enumerate(frames):
        direction = _signal_direction(frame)
        if direction == current_direction:
            continue

        if current_direction is not None and start is not None and idx - start >= min_frames:
            out.append((start, idx - 1, current_direction))

        current_direction = direction
        start = idx if direction is not None else None

    if current_direction is not None and start is not None and len(frames) - start >= min_frames:
        out.append((start, len(frames) - 1, current_direction))

    return out


def detect_speeding_events(
    frames: list[NormalizedSeiFrame],
    thresholds: SpeedingThresholds | None = None,
) -> list[EasyEvent]:
    cfg = thresholds or SpeedingThresholds()
    if not frames:
        return []

    min_frames = max(1, int(round(cfg.min_event_duration_sec * cfg.source_fps)))
    speed = [frame.vehicle_speed_mps for frame in frames]
    speed_limit = [frame.speed_limit_mps for frame in frames]
    overspeed = [
        (speed[idx] - speed_limit[idx]) if speed_limit[idx] is not None else 0.0
        for idx in range(len(frames))
    ]

    speeding_mask = [
        speed_limit[idx] is not None
        and speed_limit[idx] >= cfg.min_speed_limit_mps
        and overspeed[idx] >= cfg.speeding_delta_mps
        and overspeed[idx] < cfg.severe_speeding_delta_mps
        for idx in range(len(frames))
    ]
    severe_mask = [
        speed_limit[idx] is not None
        and speed_limit[idx] >= cfg.min_speed_limit_mps
        and overspeed[idx] >= cfg.severe_speeding_delta_mps
        for idx in range(len(frames))
    ]

    events: list[EasyEvent] = []

    for start, end in _segments(speeding_mask, min_frames=min_frames):
        window_overspeed = overspeed[start : end + 1]
        window_speed = speed[start : end + 1]
        window_limit = [value for value in speed_limit[start : end + 1] if value is not None]
        peak_overspeed = max(window_overspeed) if window_overspeed else 0.0
        mean_overspeed = sum(window_overspeed) / max(1, len(window_overspeed))
        confidence = _clamp(0.55 + peak_overspeed / 10.0)
        events.append(
            _build_event(
                frames=frames,
                event_type="speeding",
                start_idx=start,
                end_idx=end,
                confidence=confidence,
                summary="Vehicle speed exceeded detected road speed limit.",
                evidence={
                    "peak_ego_speed_mps": round(max(window_speed), 3) if window_speed else 0.0,
                    "mean_ego_speed_mps": round(sum(window_speed) / max(1, len(window_speed)), 3)
                    if window_speed
                    else 0.0,
                    "mean_speed_limit_mps": round(sum(window_limit) / max(1, len(window_limit)), 3)
                    if window_limit
                    else None,
                    "peak_overspeed_mps": round(peak_overspeed, 3),
                    "mean_overspeed_mps": round(mean_overspeed, 3),
                },
            )
        )

    for start, end in _segments(severe_mask, min_frames=min_frames):
        window_overspeed = overspeed[start : end + 1]
        window_speed = speed[start : end + 1]
        window_limit = [value for value in speed_limit[start : end + 1] if value is not None]
        peak_overspeed = max(window_overspeed) if window_overspeed else 0.0
        mean_overspeed = sum(window_overspeed) / max(1, len(window_overspeed))
        confidence = _clamp(0.72 + peak_overspeed / 12.0)
        events.append(
            _build_event(
                frames=frames,
                event_type="severe_speeding",
                start_idx=start,
                end_idx=end,
                confidence=confidence,
                summary="Vehicle speed exceeded detected road speed limit by a large margin.",
                evidence={
                    "peak_ego_speed_mps": round(max(window_speed), 3) if window_speed else 0.0,
                    "mean_ego_speed_mps": round(sum(window_speed) / max(1, len(window_speed)), 3)
                    if window_speed
                    else 0.0,
                    "mean_speed_limit_mps": round(sum(window_limit) / max(1, len(window_limit)), 3)
                    if window_limit
                    else None,
                    "peak_overspeed_mps": round(peak_overspeed, 3),
                    "mean_overspeed_mps": round(mean_overspeed, 3),
                },
            )
        )

    events.sort(key=lambda event: (event.start_frame, event.event_type))
    return events


def detect_lane_departure_events(
    frames: list[NormalizedSeiFrame],
    thresholds: LaneDepartureThresholds | None = None,
) -> list[EasyEvent]:
    cfg = thresholds or LaneDepartureThresholds()
    if not frames:
        return []

    min_frames = max(1, int(round(cfg.min_event_duration_sec * cfg.source_fps)))
    grace_frames = max(0, int(round(cfg.blinker_grace_sec * cfg.source_fps)))

    speed = [frame.vehicle_speed_mps for frame in frames]
    steer = [frame.steering_wheel_angle for frame in frames]
    lateral_accel = [abs(frame.linear_acceleration_mps2_y) for frame in frames]
    heading = _unwrap_heading_deg([frame.heading_deg for frame in frames])
    heading_delta = [0.0]
    for idx in range(1, len(heading)):
        heading_delta.append(heading[idx] - heading[idx - 1])

    lane_motion_mask = [
        speed[idx] >= cfg.min_speed_mps
        and not frames[idx].blinker_on_left
        and not frames[idx].blinker_on_right
        and abs(steer[idx]) <= cfg.max_steering_deg
        and lateral_accel[idx] <= cfg.max_lateral_accel_mps2
        and (
            abs(steer[idx]) >= cfg.min_steering_deg
            or lateral_accel[idx] >= cfg.min_lateral_accel_mps2
        )
        and abs(heading_delta[idx]) >= cfg.min_heading_delta_deg_per_frame
        for idx in range(len(frames))
    ]

    events: list[EasyEvent] = []
    for start, end in _segments(lane_motion_mask, min_frames=min_frames):
        total_heading_change = sum(heading_delta[start : end + 1])
        abs_total_heading_change = abs(total_heading_change)
        if abs_total_heading_change < cfg.min_total_heading_change_deg:
            continue
        if abs_total_heading_change > cfg.max_total_heading_change_deg:
            continue

        direction = "left" if total_heading_change < 0 else "right"
        window_start = max(0, start - grace_frames)
        window_end = end
        left_blinker = any(frames[idx].blinker_on_left for idx in range(window_start, window_end + 1))
        right_blinker = any(frames[idx].blinker_on_right for idx in range(window_start, window_end + 1))
        expected_blinker_active = left_blinker if direction == "left" else right_blinker
        if expected_blinker_active:
            continue

        peak_steering = max(abs(value) for value in steer[start : end + 1])
        peak_lateral = max(lateral_accel[start : end + 1])
        confidence = _clamp(
            0.52
            + abs_total_heading_change / 15.0
            + max(0.0, peak_lateral - cfg.min_lateral_accel_mps2) / 3.0
            + max(0.0, peak_steering - cfg.min_steering_deg) / 40.0
        )

        events.append(
            _build_event(
                frames=frames,
                event_type="lane_departure",
                start_idx=start,
                end_idx=end,
                confidence=confidence,
                summary="Lane departure inferred from lateral motion without matching turn-signal usage.",
                evidence={
                    "lane_change_direction": direction,
                    "total_heading_change_deg": round(total_heading_change, 3),
                    "peak_steering_wheel_angle_deg": round(peak_steering, 3),
                    "peak_lateral_acceleration_mps2_y": round(peak_lateral, 3),
                    "left_blinker_active": left_blinker,
                    "right_blinker_active": right_blinker,
                    "signal_window_start_frame": frames[window_start].frame_seq_no,
                    "signal_window_end_frame": frames[window_end].frame_seq_no,
                },
            )
        )

    # Signaled lane departure uses the active blinker direction as intent and
    # verifies a directional heading change occurred in that same window.
    signaled_min_frames = max(1, int(round(cfg.signaled_min_event_duration_sec * cfg.source_fps)))
    for start, end, direction in _signal_direction_segments(frames, min_frames=signaled_min_frames):
        window_speed = speed[start : end + 1]
        mean_speed = sum(window_speed) / max(1, len(window_speed))
        if mean_speed < cfg.signaled_min_speed_mps:
            continue

        directional_heading_delta = [
            ((-1.0 if direction == "left" else 1.0) * heading_delta[idx]) for idx in range(start, end + 1)
        ]
        total_heading_change = sum(heading_delta[start : end + 1])
        expected_sign = -1.0 if direction == "left" else 1.0
        directional_heading_change = sum(directional_heading_delta)
        if directional_heading_change < cfg.signaled_min_total_heading_change_deg:
            continue
        if directional_heading_change > cfg.signaled_max_total_heading_change_deg:
            continue

        positive_directional_change = [max(0.0, value) for value in directional_heading_delta]
        directional_total_positive = sum(positive_directional_change)
        start_ratio = _clamp(cfg.signaled_motion_start_ratio, low=0.0, high=1.0)
        end_ratio = _clamp(cfg.signaled_motion_end_ratio, low=0.0, high=1.0)
        if end_ratio < start_ratio:
            end_ratio = start_ratio

        event_start_idx = start
        event_end_idx = end
        if directional_total_positive > 0.0:
            start_target = directional_total_positive * start_ratio
            end_target = directional_total_positive * end_ratio

            cumulative = 0.0
            found_start = False
            for offset, value in enumerate(positive_directional_change):
                cumulative += value
                idx = start + offset
                if not found_start and cumulative >= start_target:
                    event_start_idx = idx
                    found_start = True
                if cumulative >= end_target:
                    event_end_idx = idx
                    break
            if event_end_idx < event_start_idx:
                event_end_idx = event_start_idx

        event_steer = steer[event_start_idx : event_end_idx + 1]
        event_lateral = lateral_accel[event_start_idx : event_end_idx + 1]
        event_heading_change = sum(heading_delta[event_start_idx : event_end_idx + 1])
        event_directional_heading_change = event_heading_change * expected_sign

        peak_steering = max(abs(value) for value in event_steer)
        peak_lateral = max(event_lateral)
        if (
            peak_steering < cfg.signaled_min_steering_deg
            and peak_lateral < cfg.signaled_min_lateral_accel_mps2
        ):
            continue

        confidence = _clamp(
            0.56
            + directional_heading_change / 8.0
            + max(0.0, peak_lateral - cfg.signaled_min_lateral_accel_mps2) / 2.5
            + max(0.0, peak_steering - cfg.signaled_min_steering_deg) / 30.0
        )

        events.append(
            _build_event(
                frames=frames,
                event_type="signaled_lane_departure",
                start_idx=event_start_idx,
                end_idx=event_end_idx,
                confidence=confidence,
                summary="Signaled lane departure inferred from directional motion while turn signal was active.",
                evidence={
                    "lane_change_direction": direction,
                    "total_heading_change_deg": round(event_heading_change, 3),
                    "directional_heading_change_deg": round(directional_heading_change, 3),
                    "directional_heading_change_motion_window_deg": round(event_directional_heading_change, 3),
                    "mean_ego_speed_mps": round(mean_speed, 3),
                    "peak_steering_wheel_angle_deg": round(peak_steering, 3),
                    "peak_lateral_acceleration_mps2_y": round(peak_lateral, 3),
                    "left_blinker_active": direction == "left",
                    "right_blinker_active": direction == "right",
                    "signal_window_start_frame": frames[start].frame_seq_no,
                    "signal_window_end_frame": frames[end].frame_seq_no,
                    "motion_window_start_frame": frames[event_start_idx].frame_seq_no,
                    "motion_window_end_frame": frames[event_end_idx].frame_seq_no,
                },
            )
        )

    events.sort(key=lambda event: (event.start_frame, event.event_type))
    return events
