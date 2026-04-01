from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from typing import Any, Protocol

from .easy_events import EasyEvent
from .sei import NormalizedSeiFrame

_FOLLOWING_CLASSES = {"bus", "car", "motorcycle", "truck"}
_VRU_CLASSES = {"bicycle", "motorcycle", "person"}
_PEDESTRIAN_CLASSES = {"pedestrian", "person"}
_OBJECT_IN_LANE_EXCLUDED_CLASSES = {"car", "pedestrian", "person", "truck"}


class _DetectedBoxLike(Protocol):
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


class _DetectedFrameLike(Protocol):
    frame_seq_no: int
    timestamp_sec: float
    detections: list[_DetectedBoxLike]


class _VideoDetectionBatchLike(Protocol):
    sampled_fps: float
    input_width: int
    input_height: int
    frames: list[_DetectedFrameLike]


@dataclass(frozen=True)
class ObjectSafetyThresholds:
    detection_sample_fps: float = 2.0
    min_vehicle_speed_mps: float = 3.0
    min_box_height_ratio: float = 0.035
    ego_lane_horizon_y_ratio: float = 0.5
    ego_lane_bottom_half_width_ratio: float = 0.4
    ego_lane_top_half_width_ratio: float = 0.02
    ego_lane_top_center_shift_ratio: float = 0.16
    ego_lane_risk_margin_ratio: float = 0.1
    max_roi_steering_wheel_angle_deg: float = 45.0
    min_estimated_distance_m: float = 4.0
    max_estimated_distance_m: float = 60.0
    following_headway_sec: float = 1.8
    following_max_distance_m: float = 35.0
    following_min_duration_sec: float = 1.0
    tailgating_headway_sec: float = 1.0
    tailgating_max_distance_m: float = 20.0
    tailgating_min_duration_sec: float = 1.0
    fcw_ttc_sec: float = 2.7
    fcw_headway_sec: float = 1.5
    fcw_max_distance_m: float = 20.0
    fcw_min_duration_sec: float = 0.5
    collision_warning_min_vehicle_speed_mps: float = 20.0 / 3.6
    collision_warning_ttc_sec: float = 2.0
    collision_warning_distance_m: float = 8.0
    collision_warning_min_duration_sec: float = 0.5
    near_collision_ttc_sec: float = 1.2
    near_collision_distance_m: float = 6.0
    near_collision_min_duration_sec: float = 0.5
    near_pedestrian_ttc_sec: float = 1.5
    near_pedestrian_distance_m: float = 6.0
    near_pedestrian_min_duration_sec: float = 0.5
    object_in_lane_distance_m: float = 18.0
    object_in_lane_min_duration_sec: float = 0.5
    vru_risk_ttc_sec: float = 3.0
    vru_risk_distance_m: float = 12.0
    vru_risk_min_duration_sec: float = 0.5
    association_center_tolerance_ratio: float = 0.16
    association_distance_tolerance_m: float = 20.0
    association_max_gap_sec: float = 1.2


@dataclass(frozen=True)
class _ScoredDetection:
    class_name: str
    confidence: float
    center_x_px: float
    center_x_ratio: float
    bottom_y_px: float
    bottom_y_ratio: float
    box_height_ratio: float
    estimated_distance_m: float
    in_ego_lane: bool
    in_risk_corridor: bool
    lane_offset_ratio: float


@dataclass(frozen=True)
class _FrameRiskMetrics:
    frame_seq_no: int
    timestamp_sec: float
    ego_speed_mps: float
    steering_wheel_angle: float
    brake_applied: bool
    ego_lane_center_shift_px: float
    lead_vehicle: _ScoredDetection | None
    lead_headway_sec: float | None
    lead_ttc_sec: float | None
    collision_target: _ScoredDetection | None
    collision_ttc_sec: float | None
    pedestrian_target: _ScoredDetection | None
    pedestrian_ttc_sec: float | None
    obstacle_target: _ScoredDetection | None
    vru_target: _ScoredDetection | None
    vru_ttc_sec: float | None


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


def _normalize_class_name(class_name: str) -> str:
    normalized = class_name.strip().lower().replace("-", " ").replace("_", " ")
    aliases = {
        "bike": "bicycle",
        "motorbike": "motorcycle",
        "pedestrian": "person",
    }
    return aliases.get(normalized, normalized)


def _estimate_distance_m(
    bottom_y_ratio: float,
    *,
    thresholds: ObjectSafetyThresholds,
) -> float:
    horizon_ratio = _clamp(thresholds.ego_lane_horizon_y_ratio, low=0.05, high=0.9)
    if bottom_y_ratio <= horizon_ratio:
        return thresholds.max_estimated_distance_m

    normalized_depth = _clamp((1.0 - bottom_y_ratio) / max(1e-3, 1.0 - horizon_ratio))
    distance = thresholds.min_estimated_distance_m + (
        (normalized_depth**2) * (thresholds.max_estimated_distance_m - thresholds.min_estimated_distance_m)
    )
    return round(distance, 3)


def _lane_geometry(
    *,
    input_width: int,
    input_height: int,
    steering_wheel_angle: float,
    thresholds: ObjectSafetyThresholds,
) -> tuple[float, float, float, float, float]:
    horizon_y_px = input_height * thresholds.ego_lane_horizon_y_ratio
    steering_ratio = _clamp(
        steering_wheel_angle / max(thresholds.max_roi_steering_wheel_angle_deg, 1.0),
        low=-1.0,
        high=1.0,
    )
    bottom_center_x = input_width / 2.0
    top_center_x = bottom_center_x + (steering_ratio * thresholds.ego_lane_top_center_shift_ratio * input_width)
    bottom_half_width = input_width * thresholds.ego_lane_bottom_half_width_ratio * (1.0 + 0.12 * abs(steering_ratio))
    top_half_width = input_width * thresholds.ego_lane_top_half_width_ratio * (1.0 + 0.3 * abs(steering_ratio))
    return horizon_y_px, bottom_center_x, top_center_x, bottom_half_width, top_half_width


def _lane_projection(
    *,
    center_x_px: float,
    bottom_y_px: float,
    input_width: int,
    input_height: int,
    steering_wheel_angle: float,
    thresholds: ObjectSafetyThresholds,
) -> tuple[bool, bool, float, float]:
    horizon_y_px, bottom_center_x, top_center_x, bottom_half_width, top_half_width = _lane_geometry(
        input_width=input_width,
        input_height=input_height,
        steering_wheel_angle=steering_wheel_angle,
        thresholds=thresholds,
    )
    if bottom_y_px < horizon_y_px:
        return False, False, float("inf"), top_center_x - bottom_center_x

    interpolation = _clamp((bottom_y_px - horizon_y_px) / max(1.0, input_height - horizon_y_px))
    lane_center_x = top_center_x + (interpolation * (bottom_center_x - top_center_x))
    lane_half_width = top_half_width + (interpolation * (bottom_half_width - top_half_width))
    lane_half_width = max(lane_half_width, 1.0)
    lane_offset_ratio = abs(center_x_px - lane_center_x) / lane_half_width
    extra_margin_px = input_width * thresholds.ego_lane_risk_margin_ratio
    in_ego_lane = lane_offset_ratio <= 1.0
    in_risk_corridor = abs(center_x_px - lane_center_x) <= (lane_half_width + extra_margin_px)
    return in_ego_lane, in_risk_corridor, lane_offset_ratio, top_center_x - bottom_center_x


def _nearest_sei_frame(
    frame_seq_no: int,
    *,
    seq_nos: list[int],
    frames: list[NormalizedSeiFrame],
) -> NormalizedSeiFrame:
    if not frames:
        raise ValueError("SEI frames are required for object safety event detection")

    index = bisect_left(seq_nos, frame_seq_no)
    if index <= 0:
        return frames[0]
    if index >= len(frames):
        return frames[-1]

    left = frames[index - 1]
    right = frames[index]
    if abs(left.frame_seq_no - frame_seq_no) <= abs(right.frame_seq_no - frame_seq_no):
        return left
    return right


def _score_detection(
    detection: _DetectedBoxLike,
    *,
    sei_frame: NormalizedSeiFrame,
    input_width: int,
    input_height: int,
    thresholds: ObjectSafetyThresholds,
) -> _ScoredDetection | None:
    center_x_px = max(0.0, min(input_width, (float(detection.x1) + float(detection.x2)) / 2.0))
    bottom_y_px = max(0.0, min(input_height, float(detection.y2)))
    box_height_ratio = max(0.0, float(detection.y2) - float(detection.y1)) / max(1.0, input_height)
    bottom_y_ratio = bottom_y_px / max(1.0, input_height)
    if box_height_ratio < thresholds.min_box_height_ratio and bottom_y_ratio < thresholds.ego_lane_horizon_y_ratio:
        return None

    in_ego_lane, in_risk_corridor, lane_offset_ratio, _ = _lane_projection(
        center_x_px=center_x_px,
        bottom_y_px=bottom_y_px,
        input_width=input_width,
        input_height=input_height,
        steering_wheel_angle=sei_frame.steering_wheel_angle,
        thresholds=thresholds,
    )
    return _ScoredDetection(
        class_name=_normalize_class_name(detection.class_name),
        confidence=float(detection.confidence),
        center_x_px=center_x_px,
        center_x_ratio=center_x_px / max(1.0, input_width),
        bottom_y_px=bottom_y_px,
        bottom_y_ratio=bottom_y_ratio,
        box_height_ratio=box_height_ratio,
        estimated_distance_m=_estimate_distance_m(bottom_y_ratio, thresholds=thresholds),
        in_ego_lane=in_ego_lane,
        in_risk_corridor=in_risk_corridor,
        lane_offset_ratio=lane_offset_ratio,
    )


def _matches_prior(
    previous: _ScoredDetection | None,
    current: _ScoredDetection | None,
    *,
    thresholds: ObjectSafetyThresholds,
    group: str,
) -> bool:
    if previous is None or current is None:
        return False

    if group == "vehicle":
        if previous.class_name not in _FOLLOWING_CLASSES or current.class_name not in _FOLLOWING_CLASSES:
            return False
    elif group == "vru":
        if previous.class_name not in _VRU_CLASSES or current.class_name not in _VRU_CLASSES:
            return False
    elif group == "pedestrian":
        if previous.class_name not in _PEDESTRIAN_CLASSES or current.class_name not in _PEDESTRIAN_CLASSES:
            return False
    elif previous.class_name != current.class_name:
        return False

    return (
        abs(previous.center_x_ratio - current.center_x_ratio) <= thresholds.association_center_tolerance_ratio
        and abs(previous.estimated_distance_m - current.estimated_distance_m)
        <= thresholds.association_distance_tolerance_m
    )


def _estimate_ttc_sec(
    previous: _ScoredDetection | None,
    current: _ScoredDetection | None,
    *,
    previous_timestamp_sec: float | None,
    current_timestamp_sec: float,
    thresholds: ObjectSafetyThresholds,
    group: str,
) -> float | None:
    if (
        previous is None
        or current is None
        or previous_timestamp_sec is None
        or current_timestamp_sec <= previous_timestamp_sec
    ):
        return None

    delta_t = current_timestamp_sec - previous_timestamp_sec
    if delta_t > thresholds.association_max_gap_sec:
        return None
    if not _matches_prior(previous, current, thresholds=thresholds, group=group):
        return None

    closing_speed_mps = max(0.0, previous.estimated_distance_m - current.estimated_distance_m) / delta_t
    if closing_speed_mps <= 0.1:
        return None
    return round(current.estimated_distance_m / closing_speed_mps, 3)


def _build_frame_metrics(
    sei_frames: list[NormalizedSeiFrame],
    detections: _VideoDetectionBatchLike,
    thresholds: ObjectSafetyThresholds,
) -> list[_FrameRiskMetrics]:
    if not sei_frames:
        return []

    seq_nos = [frame.frame_seq_no for frame in sei_frames]
    metrics: list[_FrameRiskMetrics] = []
    previous_lead: _ScoredDetection | None = None
    previous_lead_ts: float | None = None
    previous_collision_target: _ScoredDetection | None = None
    previous_collision_ts: float | None = None
    previous_pedestrian: _ScoredDetection | None = None
    previous_pedestrian_ts: float | None = None
    previous_vru: _ScoredDetection | None = None
    previous_vru_ts: float | None = None

    for detection_frame in detections.frames:
        sei_frame = _nearest_sei_frame(detection_frame.frame_seq_no, seq_nos=seq_nos, frames=sei_frames)
        scored = [
            candidate
            for candidate in (
                _score_detection(
                    detection,
                    sei_frame=sei_frame,
                    input_width=detections.input_width,
                    input_height=detections.input_height,
                    thresholds=thresholds,
                )
                for detection in detection_frame.detections
            )
            if candidate is not None
        ]
        scored.sort(key=lambda candidate: (candidate.estimated_distance_m, candidate.lane_offset_ratio))

        lead_candidates = [
            candidate
            for candidate in scored
            if candidate.in_ego_lane and candidate.class_name in _FOLLOWING_CLASSES
        ]
        collision_candidates = [
            candidate
            for candidate in scored
            if candidate.in_ego_lane and candidate.class_name not in _PEDESTRIAN_CLASSES
        ]
        pedestrian_candidates = [
            candidate
            for candidate in scored
            if candidate.class_name in _PEDESTRIAN_CLASSES and candidate.in_risk_corridor
        ]
        obstacle_candidates = [
            candidate
            for candidate in scored
            if candidate.in_ego_lane and candidate.class_name not in _OBJECT_IN_LANE_EXCLUDED_CLASSES
        ]
        vru_candidates = [
            candidate
            for candidate in scored
            if candidate.class_name in _VRU_CLASSES and candidate.in_risk_corridor
        ]

        lead_vehicle = lead_candidates[0] if lead_candidates else None
        collision_target = collision_candidates[0] if collision_candidates else None
        pedestrian_target = pedestrian_candidates[0] if pedestrian_candidates else None
        obstacle_target = obstacle_candidates[0] if obstacle_candidates else None
        vru_target = vru_candidates[0] if vru_candidates else None

        lead_headway_sec = None
        if lead_vehicle is not None and sei_frame.vehicle_speed_mps >= thresholds.min_vehicle_speed_mps:
            lead_headway_sec = round(lead_vehicle.estimated_distance_m / max(sei_frame.vehicle_speed_mps, 0.1), 3)

        lead_ttc_sec = _estimate_ttc_sec(
            previous_lead,
            lead_vehicle,
            previous_timestamp_sec=previous_lead_ts,
            current_timestamp_sec=detection_frame.timestamp_sec,
            thresholds=thresholds,
            group="vehicle",
        )
        collision_ttc_sec = _estimate_ttc_sec(
            previous_collision_target,
            collision_target,
            previous_timestamp_sec=previous_collision_ts,
            current_timestamp_sec=detection_frame.timestamp_sec,
            thresholds=thresholds,
            group="collision",
        )
        pedestrian_ttc_sec = _estimate_ttc_sec(
            previous_pedestrian,
            pedestrian_target,
            previous_timestamp_sec=previous_pedestrian_ts,
            current_timestamp_sec=detection_frame.timestamp_sec,
            thresholds=thresholds,
            group="pedestrian",
        )
        vru_ttc_sec = _estimate_ttc_sec(
            previous_vru,
            vru_target,
            previous_timestamp_sec=previous_vru_ts,
            current_timestamp_sec=detection_frame.timestamp_sec,
            thresholds=thresholds,
            group="vru",
        )
        _, _, _, ego_lane_center_shift_px = _lane_projection(
            center_x_px=detections.input_width / 2.0,
            bottom_y_px=float(detections.input_height),
            input_width=detections.input_width,
            input_height=detections.input_height,
            steering_wheel_angle=sei_frame.steering_wheel_angle,
            thresholds=thresholds,
        )

        metrics.append(
            _FrameRiskMetrics(
                frame_seq_no=detection_frame.frame_seq_no,
                timestamp_sec=detection_frame.timestamp_sec,
                ego_speed_mps=sei_frame.vehicle_speed_mps,
                steering_wheel_angle=sei_frame.steering_wheel_angle,
                brake_applied=sei_frame.brake_applied,
                ego_lane_center_shift_px=ego_lane_center_shift_px,
                lead_vehicle=lead_vehicle,
                lead_headway_sec=lead_headway_sec,
                lead_ttc_sec=lead_ttc_sec,
                collision_target=collision_target,
                collision_ttc_sec=collision_ttc_sec,
                pedestrian_target=pedestrian_target,
                pedestrian_ttc_sec=pedestrian_ttc_sec,
                obstacle_target=obstacle_target,
                vru_target=vru_target,
                vru_ttc_sec=vru_ttc_sec,
            )
        )

        previous_lead = lead_vehicle
        previous_lead_ts = detection_frame.timestamp_sec if lead_vehicle is not None else None
        previous_collision_target = collision_target
        previous_collision_ts = detection_frame.timestamp_sec if collision_target is not None else None
        previous_pedestrian = pedestrian_target
        previous_pedestrian_ts = detection_frame.timestamp_sec if pedestrian_target is not None else None
        previous_vru = vru_target
        previous_vru_ts = detection_frame.timestamp_sec if vru_target is not None else None

    return metrics


def _build_event(
    metrics: list[_FrameRiskMetrics],
    *,
    event_type: str,
    start_idx: int,
    end_idx: int,
    confidence: float,
    summary: str,
    evidence: dict[str, Any],
) -> EasyEvent:
    start = metrics[start_idx]
    end = metrics[end_idx]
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


def _window_duration_sec(window: list[_FrameRiskMetrics]) -> float:
    if len(window) <= 1:
        return 0.0
    return max(0.0, window[-1].timestamp_sec - window[0].timestamp_sec)


def _build_following_like_event(
    metrics: list[_FrameRiskMetrics],
    *,
    start_idx: int,
    end_idx: int,
    event_type: str,
    headway_threshold_sec: float,
    summary: str,
    base_confidence: float,
) -> EasyEvent:
    window = metrics[start_idx : end_idx + 1]
    lead_vehicle_frames = [
        metric for metric in window if metric.lead_vehicle is not None and metric.lead_headway_sec is not None
    ]
    min_headway = min(metric.lead_headway_sec for metric in lead_vehicle_frames if metric.lead_headway_sec is not None)
    min_distance = min(
        metric.lead_vehicle.estimated_distance_m for metric in lead_vehicle_frames if metric.lead_vehicle is not None
    )
    min_ttc = min(
        (metric.lead_ttc_sec for metric in lead_vehicle_frames if metric.lead_ttc_sec is not None),
        default=None,
    )
    duration_sec = _window_duration_sec(window)
    confidence = _clamp(
        base_confidence
        + max(0.0, headway_threshold_sec - min_headway) / max(headway_threshold_sec, 0.1) * 0.28
        + min(0.14, duration_sec / 4.0),
    )
    return _build_event(
        metrics,
        event_type=event_type,
        start_idx=start_idx,
        end_idx=end_idx,
        confidence=confidence,
        summary=summary,
        evidence={
            "distance_estimation_basis": "bbox_bottom_y",
            "roi_strategy": "steering_adjusted_ego_lane",
            "lead_object_classes": sorted(
                {metric.lead_vehicle.class_name for metric in lead_vehicle_frames if metric.lead_vehicle is not None}
            ),
            "min_estimated_distance_m": round(min_distance, 3),
            "min_headway_sec": round(min_headway, 3),
            "min_ttc_sec": min_ttc,
            "peak_ego_speed_mps": round(max(metric.ego_speed_mps for metric in window), 3),
            "max_abs_steering_wheel_angle_deg": round(max(abs(metric.steering_wheel_angle) for metric in window), 3),
            "max_abs_ego_lane_center_shift_px": round(max(abs(metric.ego_lane_center_shift_px) for metric in window), 3),
        },
    )


def _build_warning_event(
    metrics: list[_FrameRiskMetrics],
    *,
    start_idx: int,
    end_idx: int,
    event_type: str,
    target_attr: str,
    ttc_attr: str | None,
    distance_key: str,
    ttc_key: str,
    summary: str,
    distance_threshold_m: float,
    ttc_threshold_sec: float | None,
    base_confidence: float,
) -> EasyEvent:
    window = metrics[start_idx : end_idx + 1]
    target_frames = [metric for metric in window if getattr(metric, target_attr) is not None]
    min_distance = min(getattr(metric, target_attr).estimated_distance_m for metric in target_frames)
    min_ttc = None
    if ttc_attr is not None:
        ttc_values = [getattr(metric, ttc_attr) for metric in target_frames if getattr(metric, ttc_attr) is not None]
        if ttc_values:
            min_ttc = min(ttc_values)

    distance_score = max(0.0, distance_threshold_m - min_distance) / max(distance_threshold_m, 0.1)
    ttc_score = 0.0
    if ttc_threshold_sec is not None and min_ttc is not None:
        ttc_score = max(0.0, ttc_threshold_sec - min_ttc) / max(ttc_threshold_sec, 0.1)
    duration_sec = _window_duration_sec(window)
    confidence = _clamp(base_confidence + 0.24 * max(distance_score, ttc_score) + min(0.12, duration_sec / 3.0))
    return _build_event(
        metrics,
        event_type=event_type,
        start_idx=start_idx,
        end_idx=end_idx,
        confidence=confidence,
        summary=summary,
        evidence={
            "distance_estimation_basis": "bbox_bottom_y",
            "roi_strategy": "steering_adjusted_ego_lane",
            "target_classes": sorted({getattr(metric, target_attr).class_name for metric in target_frames}),
            distance_key: round(min_distance, 3),
            ttc_key: min_ttc,
            "peak_ego_speed_mps": round(max(metric.ego_speed_mps for metric in window), 3),
            "brake_applied_during_event": any(metric.brake_applied for metric in window),
            "max_abs_ego_lane_center_shift_px": round(max(abs(metric.ego_lane_center_shift_px) for metric in window), 3),
        },
    )


def detect_object_safety_events(
    sei_frames: list[NormalizedSeiFrame],
    detections: _VideoDetectionBatchLike,
    *,
    thresholds: ObjectSafetyThresholds | None = None,
) -> list[EasyEvent]:
    cfg = thresholds or ObjectSafetyThresholds()
    if not sei_frames or not detections.frames:
        return []

    metrics = _build_frame_metrics(sei_frames, detections, cfg)
    if not metrics:
        return []

    sample_fps = detections.sampled_fps if detections.sampled_fps > 0 else cfg.detection_sample_fps

    following_mask = [
        metric.lead_vehicle is not None
        and metric.lead_headway_sec is not None
        and metric.ego_speed_mps >= cfg.min_vehicle_speed_mps
        and metric.lead_vehicle.estimated_distance_m <= cfg.following_max_distance_m
        and metric.lead_headway_sec < cfg.following_headway_sec
        for metric in metrics
    ]
    tailgating_mask = [
        metric.lead_vehicle is not None
        and metric.lead_headway_sec is not None
        and metric.ego_speed_mps >= cfg.min_vehicle_speed_mps
        and metric.lead_vehicle.estimated_distance_m <= cfg.tailgating_max_distance_m
        and metric.lead_headway_sec < cfg.tailgating_headway_sec
        for metric in metrics
    ]
    fcw_mask = [
        metric.lead_vehicle is not None
        and metric.ego_speed_mps >= cfg.min_vehicle_speed_mps
        and metric.lead_vehicle.estimated_distance_m <= cfg.fcw_max_distance_m
        and (
            (metric.lead_ttc_sec is not None and metric.lead_ttc_sec < cfg.fcw_ttc_sec)
            or (metric.lead_headway_sec is not None and metric.lead_headway_sec < cfg.fcw_headway_sec)
        )
        for metric in metrics
    ]
    collision_warning_mask = [
        metric.lead_vehicle is not None
        and metric.lead_vehicle.class_name == "car"
        and metric.ego_speed_mps > cfg.collision_warning_min_vehicle_speed_mps
        and metric.lead_vehicle.estimated_distance_m <= cfg.collision_warning_distance_m
        for metric in metrics
    ]
    near_collision_mask = [
        metric.collision_target is not None
        and (
            metric.collision_target.estimated_distance_m <= cfg.near_collision_distance_m
            or (metric.collision_ttc_sec is not None and metric.collision_ttc_sec < cfg.near_collision_ttc_sec)
        )
        for metric in metrics
    ]
    near_pedestrian_mask = [
        metric.pedestrian_target is not None
        and (
            metric.pedestrian_target.estimated_distance_m <= cfg.near_pedestrian_distance_m
            or (metric.pedestrian_ttc_sec is not None and metric.pedestrian_ttc_sec < cfg.near_pedestrian_ttc_sec)
        )
        for metric in metrics
    ]
    object_in_lane_mask = [
        metric.obstacle_target is not None
        and metric.obstacle_target.estimated_distance_m <= cfg.object_in_lane_distance_m
        for metric in metrics
    ]
    vru_at_risk_mask = [
        metric.vru_target is not None
        and (
            metric.vru_target.estimated_distance_m <= cfg.vru_risk_distance_m
            or (metric.vru_ttc_sec is not None and metric.vru_ttc_sec < cfg.vru_risk_ttc_sec)
        )
        for metric in metrics
    ]

    events: list[EasyEvent] = []

    following_min_frames = max(1, int(round(cfg.following_min_duration_sec * sample_fps)))
    for start_idx, end_idx in _segments(following_mask, min_frames=following_min_frames):
        events.append(
            _build_following_like_event(
                metrics,
                start_idx=start_idx,
                end_idx=end_idx,
                event_type="following_distance",
                headway_threshold_sec=cfg.following_headway_sec,
                summary="Reduced following distance inferred from a lead vehicle inside the steering-adjusted ego-lane ROI.",
                base_confidence=0.58,
            )
        )

    tailgating_min_frames = max(1, int(round(cfg.tailgating_min_duration_sec * sample_fps)))
    for start_idx, end_idx in _segments(tailgating_mask, min_frames=tailgating_min_frames):
        events.append(
            _build_following_like_event(
                metrics,
                start_idx=start_idx,
                end_idx=end_idx,
                event_type="tailgating",
                headway_threshold_sec=cfg.tailgating_headway_sec,
                summary="Tailgating inferred from a very short headway to a lead vehicle inside the steering-adjusted ego-lane ROI.",
                base_confidence=0.72,
            )
        )

    fcw_min_frames = max(1, int(round(cfg.fcw_min_duration_sec * sample_fps)))
    for start_idx, end_idx in _segments(fcw_mask, min_frames=fcw_min_frames):
        events.append(
            _build_warning_event(
                metrics,
                start_idx=start_idx,
                end_idx=end_idx,
                event_type="fcw_warning",
                target_attr="lead_vehicle",
                ttc_attr="lead_ttc_sec",
                distance_key="min_estimated_distance_m",
                ttc_key="min_lead_ttc_sec",
                summary="Forward collision warning inferred from a rapidly closing lead vehicle in the ego lane.",
                distance_threshold_m=cfg.fcw_max_distance_m,
                ttc_threshold_sec=cfg.fcw_ttc_sec,
                base_confidence=0.66,
            )
        )

    collision_warning_min_frames = max(1, int(round(cfg.collision_warning_min_duration_sec * sample_fps)))
    for start_idx, end_idx in _segments(collision_warning_mask, min_frames=collision_warning_min_frames):
        events.append(
            _build_warning_event(
                metrics,
                start_idx=start_idx,
                end_idx=end_idx,
                event_type="collision_warning",
                target_attr="lead_vehicle",
                ttc_attr="lead_ttc_sec",
                distance_key="min_estimated_distance_m",
                ttc_key="min_lead_ttc_sec",
                summary="Collision warning inferred from a very close lead car in the ego lane while ego speed exceeded 20 km/h.",
                distance_threshold_m=cfg.collision_warning_distance_m,
                ttc_threshold_sec=cfg.collision_warning_ttc_sec,
                base_confidence=0.74,
            )
        )

    near_collision_min_frames = max(1, int(round(cfg.near_collision_min_duration_sec * sample_fps)))
    for start_idx, end_idx in _segments(near_collision_mask, min_frames=near_collision_min_frames):
        events.append(
            _build_warning_event(
                metrics,
                start_idx=start_idx,
                end_idx=end_idx,
                event_type="near_collision",
                target_attr="collision_target",
                ttc_attr="collision_ttc_sec",
                distance_key="min_estimated_distance_m",
                ttc_key="min_collision_ttc_sec",
                summary="Near-collision risk inferred from a very close object in the ego lane.",
                distance_threshold_m=cfg.near_collision_distance_m,
                ttc_threshold_sec=cfg.near_collision_ttc_sec,
                base_confidence=0.82,
            )
        )

    near_pedestrian_min_frames = max(1, int(round(cfg.near_pedestrian_min_duration_sec * sample_fps)))
    for start_idx, end_idx in _segments(near_pedestrian_mask, min_frames=near_pedestrian_min_frames):
        events.append(
            _build_warning_event(
                metrics,
                start_idx=start_idx,
                end_idx=end_idx,
                event_type="near_pedestrian_collision",
                target_attr="pedestrian_target",
                ttc_attr="pedestrian_ttc_sec",
                distance_key="min_estimated_distance_m",
                ttc_key="min_pedestrian_ttc_sec",
                summary="Near pedestrian collision risk inferred from a pedestrian very close to the ego path.",
                distance_threshold_m=cfg.near_pedestrian_distance_m,
                ttc_threshold_sec=cfg.near_pedestrian_ttc_sec,
                base_confidence=0.84,
            )
        )

    object_in_lane_min_frames = max(1, int(round(cfg.object_in_lane_min_duration_sec * sample_fps)))
    for start_idx, end_idx in _segments(object_in_lane_mask, min_frames=object_in_lane_min_frames):
        window = metrics[start_idx : end_idx + 1]
        obstacle_frames = [metric for metric in window if metric.obstacle_target is not None]
        min_distance = min(
            metric.obstacle_target.estimated_distance_m for metric in obstacle_frames if metric.obstacle_target is not None
        )
        confidence = _clamp(
            0.64
            + max(0.0, cfg.object_in_lane_distance_m - min_distance) / max(cfg.object_in_lane_distance_m, 0.1) * 0.24
        )
        events.append(
            _build_event(
                metrics,
                event_type="object_in_lane",
                start_idx=start_idx,
                end_idx=end_idx,
                confidence=confidence,
                summary="Obstacle in lane inferred from a non-car, non-truck object occupying the ego lane.",
                evidence={
                    "distance_estimation_basis": "bbox_bottom_y",
                    "roi_strategy": "steering_adjusted_ego_lane",
                    "obstacle_classes": sorted(
                        {metric.obstacle_target.class_name for metric in obstacle_frames if metric.obstacle_target is not None}
                    ),
                    "min_estimated_distance_m": round(min_distance, 3),
                    "max_abs_steering_wheel_angle_deg": round(max(abs(metric.steering_wheel_angle) for metric in window), 3),
                    "max_abs_ego_lane_center_shift_px": round(max(abs(metric.ego_lane_center_shift_px) for metric in window), 3),
                },
            )
        )

    vru_risk_min_frames = max(1, int(round(cfg.vru_risk_min_duration_sec * sample_fps)))
    for start_idx, end_idx in _segments(vru_at_risk_mask, min_frames=vru_risk_min_frames):
        events.append(
            _build_warning_event(
                metrics,
                start_idx=start_idx,
                end_idx=end_idx,
                event_type="vru_at_risk",
                target_attr="vru_target",
                ttc_attr="vru_ttc_sec",
                distance_key="min_estimated_distance_m",
                ttc_key="min_vru_ttc_sec",
                summary="Vulnerable road user risk inferred from a close pedestrian, bicycle, or motorcycle near the ego path.",
                distance_threshold_m=cfg.vru_risk_distance_m,
                ttc_threshold_sec=cfg.vru_risk_ttc_sec,
                base_confidence=0.68,
            )
        )

    events.sort(key=lambda event: (event.start_frame, event.event_type))
    return events
