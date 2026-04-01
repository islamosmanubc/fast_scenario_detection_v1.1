from dataclasses import dataclass, field

from ml_core import ObjectSafetyThresholds, detect_object_safety_events
from ml_core.sei import NormalizedSeiFrame


@dataclass(frozen=True)
class FakeBox:
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True)
class FakeDetectedFrame:
    frame_seq_no: int
    timestamp_sec: float
    detections: list[FakeBox] = field(default_factory=list)


@dataclass(frozen=True)
class FakeDetectionBatch:
    sampled_fps: float
    input_width: int
    input_height: int
    frames: list[FakeDetectedFrame] = field(default_factory=list)


def _sei_frame(
    frame_seq_no: int,
    *,
    speed: float = 12.0,
    steer: float = 0.0,
    brake: bool = False,
) -> NormalizedSeiFrame:
    return NormalizedSeiFrame(
        frame_seq_no=frame_seq_no,
        timestamp_sec=frame_seq_no / 36.0,
        vehicle_speed_mps=speed,
        steering_wheel_angle=steer,
        linear_acceleration_mps2_x=0.0,
        linear_acceleration_mps2_y=0.0,
        linear_acceleration_mps2_z=0.0,
        brake_applied=brake,
        accelerator_pedal_position=0.2,
        blinker_on_left=False,
        blinker_on_right=False,
        gear_state="GEAR_DRIVE",
        heading_deg=0.0,
        autopilot_state="NONE",
        latitude_deg=47.0,
        longitude_deg=-122.0,
        raw_payload={},
    )


def test_detect_object_safety_events_cover_requested_moderate_classes() -> None:
    sei_frames = [
        _sei_frame(0, speed=10.0),
        _sei_frame(18, speed=12.0),
        _sei_frame(36, speed=12.0),
        _sei_frame(54, speed=12.0, brake=True),
        _sei_frame(72, speed=12.0, brake=True),
    ]
    detections = FakeDetectionBatch(
        sampled_fps=2.0,
        input_width=640,
        input_height=480,
        frames=[
            FakeDetectedFrame(
                frame_seq_no=18,
                timestamp_sec=18 / 36.0,
                detections=[
                    FakeBox("car", 0.95, 270.0, 240.0, 370.0, 360.0),
                ],
            ),
            FakeDetectedFrame(
                frame_seq_no=36,
                timestamp_sec=36 / 36.0,
                detections=[
                    FakeBox("car", 0.96, 270.0, 235.0, 370.0, 380.0),
                ],
            ),
            FakeDetectedFrame(
                frame_seq_no=54,
                timestamp_sec=54 / 36.0,
                detections=[
                    FakeBox("car", 0.97, 272.0, 235.0, 372.0, 420.0),
                    FakeBox("stop sign", 0.92, 300.0, 305.0, 340.0, 430.0),
                ],
            ),
            FakeDetectedFrame(
                frame_seq_no=72,
                timestamp_sec=72 / 36.0,
                detections=[
                    FakeBox("car", 0.98, 275.0, 240.0, 375.0, 450.0),
                    FakeBox("person", 0.93, 302.0, 260.0, 340.0, 455.0),
                ],
            ),
        ],
    )

    events = detect_object_safety_events(sei_frames, detections)
    event_types = {event.event_type for event in events}

    assert "following_distance" in event_types
    assert "tailgating" in event_types
    assert "fcw_warning" in event_types
    assert "collision_warning" in event_types
    assert "near_collision" in event_types
    assert "near_pedestrian_collision" in event_types
    assert "object_in_lane" in event_types
    assert "vru_at_risk" in event_types

    following_distance = next(event for event in events if event.event_type == "following_distance")
    assert following_distance.numeric_evidence["distance_estimation_basis"] == "bbox_bottom_y"
    assert following_distance.numeric_evidence["roi_strategy"] == "steering_adjusted_ego_lane"


def test_tailgating_roi_tracks_steering_angle() -> None:
    base_frames = [_sei_frame(18, speed=30.0), _sei_frame(36, speed=30.0), _sei_frame(54, speed=30.0)]
    roi_sensitive_thresholds = ObjectSafetyThresholds(
        tailgating_min_duration_sec=1.0,
        tailgating_headway_sec=1.4,
        tailgating_max_distance_m=30.0,
    )
    right_offset_lead = [
        FakeDetectedFrame(
            frame_seq_no=18,
            timestamp_sec=18 / 36.0,
            detections=[FakeBox("car", 0.95, 390.0, 230.0, 470.0, 330.0)],
        ),
        FakeDetectedFrame(
            frame_seq_no=36,
            timestamp_sec=36 / 36.0,
            detections=[FakeBox("car", 0.95, 392.0, 228.0, 472.0, 332.0)],
        ),
        FakeDetectedFrame(
            frame_seq_no=54,
            timestamp_sec=54 / 36.0,
            detections=[FakeBox("car", 0.95, 394.0, 225.0, 474.0, 334.0)],
        ),
    ]

    straight_events = detect_object_safety_events(
        base_frames,
        FakeDetectionBatch(sampled_fps=2.0, input_width=640, input_height=480, frames=right_offset_lead),
        thresholds=roi_sensitive_thresholds,
    )
    steering_events = detect_object_safety_events(
        [_sei_frame(18, speed=30.0, steer=30.0), _sei_frame(36, speed=30.0, steer=30.0), _sei_frame(54, speed=30.0, steer=30.0)],
        FakeDetectionBatch(sampled_fps=2.0, input_width=640, input_height=480, frames=right_offset_lead),
        thresholds=roi_sensitive_thresholds,
    )

    assert "tailgating" not in {event.event_type for event in straight_events}
    assert "tailgating" in {event.event_type for event in steering_events}


def test_collision_warning_requires_close_car_and_speed_above_20_kmh() -> None:
    detections = FakeDetectionBatch(
        sampled_fps=2.0,
        input_width=640,
        input_height=480,
        frames=[
            FakeDetectedFrame(
                frame_seq_no=18,
                timestamp_sec=18 / 36.0,
                detections=[FakeBox("car", 0.95, 270.0, 235.0, 370.0, 420.0)],
            ),
            FakeDetectedFrame(
                frame_seq_no=36,
                timestamp_sec=36 / 36.0,
                detections=[FakeBox("car", 0.95, 272.0, 232.0, 372.0, 425.0)],
            ),
        ],
    )

    slow_events = detect_object_safety_events(
        [_sei_frame(18, speed=5.0), _sei_frame(36, speed=5.0)],
        detections,
    )
    fast_events = detect_object_safety_events(
        [_sei_frame(18, speed=8.0), _sei_frame(36, speed=8.0)],
        detections,
    )

    assert "collision_warning" not in {event.event_type for event in slow_events}
    assert "collision_warning" in {event.event_type for event in fast_events}


def test_fcw_warning_requires_lead_vehicle_within_20_meters() -> None:
    detections = FakeDetectionBatch(
        sampled_fps=2.0,
        input_width=640,
        input_height=480,
        frames=[
            FakeDetectedFrame(
                frame_seq_no=18,
                timestamp_sec=18 / 36.0,
                detections=[FakeBox("car", 0.95, 270.0, 250.0, 370.0, 346.0)],
            ),
            FakeDetectedFrame(
                frame_seq_no=36,
                timestamp_sec=36 / 36.0,
                detections=[FakeBox("car", 0.95, 272.0, 248.0, 372.0, 346.0)],
            ),
        ],
    )

    events = detect_object_safety_events(
        [_sei_frame(18, speed=20.0), _sei_frame(36, speed=20.0)],
        detections,
    )

    assert "fcw_warning" not in {event.event_type for event in events}
