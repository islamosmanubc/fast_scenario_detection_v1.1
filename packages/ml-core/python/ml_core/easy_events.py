from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .sei import NormalizedSeiFrame


@dataclass(frozen=True)
class EasyEventThresholds:
    source_fps: float = 36.0
    harsh_brake_accel_x_mps2: float = -2.2
    harsh_accel_accel_x_mps2: float = 2.2
    harsh_turn_lateral_accel_mps2: float = 1.8
    harsh_turn_steering_deg: float = 28.0
    min_speed_mps: float = 2.0
    min_event_duration_sec: float = 0.35
    aggressive_window_sec: float = 8.0
    aggressive_min_event_count: int = 3


@dataclass(frozen=True)
class EasyEvent:
    event_type: str
    start_frame: int
    end_frame: int
    start_time_sec: float
    end_time_sec: float
    confidence: float
    severity: str
    summary: str
    tags: list[str] = field(default_factory=list)
    numeric_evidence: dict[str, Any] = field(default_factory=dict)


def _segments(
    mask: list[bool],
    min_frames: int,
) -> list[tuple[int, int]]:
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


def detect_easy_events(
    frames: list[NormalizedSeiFrame],
    thresholds: EasyEventThresholds | None = None,
) -> list[EasyEvent]:
    cfg = thresholds or EasyEventThresholds()
    if not frames:
        return []

    min_frames = max(1, int(round(cfg.min_event_duration_sec * cfg.source_fps)))
    speeds = [f.vehicle_speed_mps for f in frames]
    ax = [f.linear_acceleration_mps2_x for f in frames]
    ay = [f.linear_acceleration_mps2_y for f in frames]
    steer = [abs(f.steering_wheel_angle) for f in frames]
    brakes = [f.brake_applied for f in frames]

    harsh_brake_mask = [
        speeds[i] >= cfg.min_speed_mps
        and (ax[i] <= cfg.harsh_brake_accel_x_mps2 or brakes[i])
        for i in range(len(frames))
    ]
    harsh_accel_mask = [
        speeds[i] >= cfg.min_speed_mps and ax[i] >= cfg.harsh_accel_accel_x_mps2
        for i in range(len(frames))
    ]
    harsh_turn_mask = [
        speeds[i] >= cfg.min_speed_mps
        and (abs(ay[i]) >= cfg.harsh_turn_lateral_accel_mps2 or steer[i] >= cfg.harsh_turn_steering_deg)
        for i in range(len(frames))
    ]

    events: list[EasyEvent] = []

    for start, end in _segments(harsh_brake_mask, min_frames=min_frames):
        window = ax[start : end + 1]
        min_ax = min(window) if window else 0.0
        confidence = _clamp((abs(min_ax) - abs(cfg.harsh_brake_accel_x_mps2)) / 2.5 + 0.55)
        events.append(
            _build_event(
                frames=frames,
                event_type="harsh_brake",
                start_idx=start,
                end_idx=end,
                confidence=confidence,
                summary="Harsh brake detected from sustained deceleration and brake state.",
                evidence={
                    "min_linear_acceleration_mps2_x": round(min_ax, 3),
                    "max_speed_mps": round(max(speeds[start : end + 1]), 3),
                },
            )
        )

    for start, end in _segments(harsh_accel_mask, min_frames=min_frames):
        window = ax[start : end + 1]
        max_ax = max(window) if window else 0.0
        confidence = _clamp((max_ax - cfg.harsh_accel_accel_x_mps2) / 2.5 + 0.55)
        events.append(
            _build_event(
                frames=frames,
                event_type="harsh_accel",
                start_idx=start,
                end_idx=end,
                confidence=confidence,
                summary="Harsh acceleration detected from sustained longitudinal acceleration.",
                evidence={
                    "max_linear_acceleration_mps2_x": round(max_ax, 3),
                    "max_speed_mps": round(max(speeds[start : end + 1]), 3),
                },
            )
        )

    for start, end in _segments(harsh_turn_mask, min_frames=min_frames):
        lat_window = [abs(v) for v in ay[start : end + 1]]
        steer_window = steer[start : end + 1]
        peak_lat = max(lat_window) if lat_window else 0.0
        peak_steer = max(steer_window) if steer_window else 0.0
        confidence = _clamp(
            max(
                (peak_lat - cfg.harsh_turn_lateral_accel_mps2) / 2.0 + 0.5,
                (peak_steer - cfg.harsh_turn_steering_deg) / 30.0 + 0.5,
            )
        )
        events.append(
            _build_event(
                frames=frames,
                event_type="harsh_turn",
                start_idx=start,
                end_idx=end,
                confidence=confidence,
                summary="Harsh turn detected from lateral acceleration and steering intensity.",
                evidence={
                    "peak_lateral_acceleration_mps2_y": round(peak_lat, 3),
                    "peak_steering_wheel_angle_deg": round(peak_steer, 3),
                },
            )
        )

    events.sort(key=lambda event: (event.start_frame, event.event_type))

    # Aggressive driving is synthesized when easy events cluster in a short window.
    aggressive_window_frames = max(1, int(round(cfg.aggressive_window_sec * cfg.source_fps)))
    if events:
        for index, event in enumerate(events):
            end_limit = event.start_frame + aggressive_window_frames
            cluster = [
                candidate
                for candidate in events[index:]
                if candidate.start_frame <= end_limit and candidate.event_type != "aggressive_driving"
            ]
            if len(cluster) < cfg.aggressive_min_event_count:
                continue
            start_event = cluster[0]
            end_event = cluster[-1]
            score = _clamp(0.55 + 0.1 * len(cluster))
            events.append(
                EasyEvent(
                    event_type="aggressive_driving",
                    start_frame=start_event.start_frame,
                    end_frame=end_event.end_frame,
                    start_time_sec=start_event.start_time_sec,
                    end_time_sec=end_event.end_time_sec,
                    confidence=round(score, 3),
                    severity=_severity_from_score(score),
                    summary="Aggressive driving pattern detected from clustered harsh maneuvers.",
                    tags=["aggressive_driving"],
                    numeric_evidence={
                        "clustered_event_count": len(cluster),
                        "window_duration_sec": round(end_event.end_time_sec - start_event.start_time_sec, 3),
                        "cluster_event_types": [candidate.event_type for candidate in cluster],
                    },
                )
            )
            break

    events.sort(key=lambda event: (event.start_frame, event.event_type))
    return events
