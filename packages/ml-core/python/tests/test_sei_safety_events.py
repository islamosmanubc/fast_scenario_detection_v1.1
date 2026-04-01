from ml_core import detect_lane_departure_events, detect_speeding_events
from ml_core.sei import NormalizedSeiFrame


def _frame(
    frame_seq_no: int,
    *,
    speed: float = 12.0,
    steer: float = 0.0,
    ay: float = 0.0,
    heading_deg: float = 0.0,
    blinker_left: bool = False,
    blinker_right: bool = False,
    speed_limit: float | None = 13.0,
) -> NormalizedSeiFrame:
    return NormalizedSeiFrame(
        frame_seq_no=frame_seq_no,
        timestamp_sec=frame_seq_no / 36.0,
        vehicle_speed_mps=speed,
        steering_wheel_angle=steer,
        linear_acceleration_mps2_x=0.0,
        linear_acceleration_mps2_y=ay,
        linear_acceleration_mps2_z=0.0,
        brake_applied=False,
        accelerator_pedal_position=0.2,
        blinker_on_left=blinker_left,
        blinker_on_right=blinker_right,
        gear_state="GEAR_DRIVE",
        heading_deg=heading_deg,
        autopilot_state="NONE",
        latitude_deg=47.0,
        longitude_deg=-122.0,
        raw_payload={},
        speed_limit_mps=speed_limit,
    )


def test_detect_speeding_and_severe_speeding() -> None:
    frames: list[NormalizedSeiFrame] = []
    frames.extend([_frame(i, speed=11.0, speed_limit=12.0) for i in range(0, 24)])
    frames.extend([_frame(i, speed=15.5, speed_limit=12.0) for i in range(24, 60)])
    frames.extend([_frame(i, speed=23.0, speed_limit=12.0) for i in range(60, 96)])

    events = detect_speeding_events(frames)
    event_types = [event.event_type for event in events]

    assert "speeding" in event_types
    assert "severe_speeding" in event_types


def test_lane_departure_requires_lane_motion_without_matching_signal() -> None:
    frames: list[NormalizedSeiFrame] = []
    for idx in range(0, 20):
        frames.append(_frame(idx, speed=13.0, heading_deg=0.0))

    # Unsignaled rightward lane motion.
    heading = 0.0
    for idx in range(20, 44):
        heading += 0.22
        frames.append(_frame(idx, speed=14.0, steer=8.5, ay=0.9, heading_deg=heading))

    # Signaled motion should not count as lane departure.
    for idx in range(44, 56):
        heading += 0.2
        frames.append(
            _frame(
                idx,
                speed=14.0,
                steer=8.0,
                ay=0.8,
                heading_deg=heading,
                blinker_right=True,
            )
        )

    events = detect_lane_departure_events(frames)
    assert len(events) == 1
    assert events[0].event_type == "lane_departure"
    assert events[0].numeric_evidence["lane_change_direction"] == "right"


def test_signaled_lane_departure_detects_directional_signal_supported_changes() -> None:
    frames: list[NormalizedSeiFrame] = []
    heading = 0.0

    for idx in range(0, 24):
        frames.append(_frame(idx, speed=15.0, heading_deg=heading))

    # Signaled left lane change.
    for idx in range(24, 70):
        heading -= 0.02
        frames.append(
            _frame(
                idx,
                speed=16.0,
                steer=-2.6,
                ay=0.25,
                heading_deg=heading,
                blinker_left=True,
            )
        )

    for idx in range(70, 90):
        frames.append(_frame(idx, speed=16.0, heading_deg=heading))

    # Signaled right lane change.
    for idx in range(90, 140):
        heading += 0.025
        frames.append(
            _frame(
                idx,
                speed=16.0,
                steer=-2.2,
                ay=0.28,
                heading_deg=heading,
                blinker_right=True,
            )
        )

    for idx in range(140, 160):
        frames.append(_frame(idx, speed=16.0, heading_deg=heading))

    # Failed right-lane-change attempt: signal active but directional heading
    # change does not support an actual rightward lane change.
    for idx in range(160, 206):
        heading -= 0.003
        frames.append(
            _frame(
                idx,
                speed=8.0,
                steer=-2.8,
                ay=0.08,
                heading_deg=heading,
                blinker_right=True,
            )
        )

    events = detect_lane_departure_events(frames)
    event_types = [event.event_type for event in events]
    signaled = [event for event in events if event.event_type == "signaled_lane_departure"]

    assert "lane_departure" not in event_types
    assert len(signaled) == 2
    assert signaled[0].numeric_evidence["lane_change_direction"] == "left"
    assert signaled[1].numeric_evidence["lane_change_direction"] == "right"
