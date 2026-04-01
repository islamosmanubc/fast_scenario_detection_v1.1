from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class NormalizedSeiFrame:
    frame_seq_no: int
    timestamp_sec: float
    vehicle_speed_mps: float
    steering_wheel_angle: float
    linear_acceleration_mps2_x: float
    linear_acceleration_mps2_y: float
    linear_acceleration_mps2_z: float
    brake_applied: bool
    accelerator_pedal_position: float
    blinker_on_left: bool
    blinker_on_right: bool
    gear_state: str
    heading_deg: float
    autopilot_state: str
    latitude_deg: float | None
    longitude_deg: float | None
    raw_payload: dict[str, Any]
    speed_limit_mps: float | None = None


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y"}
    return False


def normalize_sei_rows(rows: list[dict[str, Any]]) -> list[NormalizedSeiFrame]:
    normalized: list[NormalizedSeiFrame] = []

    for index, row in enumerate(rows):
        frame_seq_no = int(_safe_float(row.get("frame_seq_no"), float(index)))
        normalized.append(
            NormalizedSeiFrame(
                frame_seq_no=frame_seq_no,
                timestamp_sec=0.0,
                vehicle_speed_mps=_safe_float(row.get("vehicle_speed_mps")),
                steering_wheel_angle=_safe_float(row.get("steering_wheel_angle")),
                linear_acceleration_mps2_x=_safe_float(row.get("linear_acceleration_mps2_x")),
                linear_acceleration_mps2_y=_safe_float(row.get("linear_acceleration_mps2_y")),
                linear_acceleration_mps2_z=_safe_float(row.get("linear_acceleration_mps2_z")),
                brake_applied=_safe_bool(row.get("brake_applied")),
                accelerator_pedal_position=_safe_float(row.get("accelerator_pedal_position")),
                blinker_on_left=_safe_bool(row.get("blinker_on_left")),
                blinker_on_right=_safe_bool(row.get("blinker_on_right")),
                gear_state=str(row.get("gear_state", "GEAR_DRIVE")),
                heading_deg=_safe_float(row.get("heading_deg")),
                autopilot_state=str(row.get("autopilot_state", "NONE")),
                latitude_deg=_safe_float(row.get("latitude_deg"), 0.0)
                if row.get("latitude_deg") is not None
                else None,
                longitude_deg=_safe_float(row.get("longitude_deg"), 0.0)
                if row.get("longitude_deg") is not None
                else None,
                raw_payload=row,
            )
        )

    normalized.sort(key=lambda item: item.frame_seq_no)
    return normalized


def synchronize_frames(
    frames: list[NormalizedSeiFrame],
    source_fps: float = 36.0,
) -> list[NormalizedSeiFrame]:
    if source_fps <= 0:
        raise ValueError("source_fps must be > 0")

    synchronized: list[NormalizedSeiFrame] = []
    previous_seq: int | None = None
    normalized_index = 0
    for frame in frames:
        seq = frame.frame_seq_no
        if previous_seq is not None and seq < previous_seq:
            seq = previous_seq + 1
        synchronized.append(
            NormalizedSeiFrame(
                **{
                    **frame.__dict__,
                    "frame_seq_no": seq,
                    "timestamp_sec": seq / source_fps,
                }
            )
        )
        previous_seq = seq
        normalized_index += 1

    if synchronized and synchronized[0].frame_seq_no != 0:
        offset = synchronized[0].frame_seq_no
        synchronized = [
            NormalizedSeiFrame(
                **{
                    **frame.__dict__,
                    "frame_seq_no": frame.frame_seq_no - offset,
                    "timestamp_sec": (frame.frame_seq_no - offset) / source_fps,
                }
            )
            for frame in synchronized
        ]

    return synchronized
