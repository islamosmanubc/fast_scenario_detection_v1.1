from ml_core import EasyEventThresholds, detect_easy_events
from ml_core.sei import NormalizedSeiFrame


def _frame(
    frame_seq_no: int,
    speed: float = 10.0,
    ax: float = 0.0,
    ay: float = 0.0,
    steer: float = 0.0,
    brake: bool = False,
) -> NormalizedSeiFrame:
    return NormalizedSeiFrame(
        frame_seq_no=frame_seq_no,
        timestamp_sec=frame_seq_no / 36.0,
        vehicle_speed_mps=speed,
        steering_wheel_angle=steer,
        linear_acceleration_mps2_x=ax,
        linear_acceleration_mps2_y=ay,
        linear_acceleration_mps2_z=0.0,
        brake_applied=brake,
        accelerator_pedal_position=0.5,
        blinker_on_left=False,
        blinker_on_right=False,
        gear_state="GEAR_DRIVE",
        heading_deg=0.0,
        autopilot_state="NONE",
        latitude_deg=None,
        longitude_deg=None,
        raw_payload={},
    )


def test_detect_easy_events_brake_accel_turn_and_aggressive() -> None:
    frames: list[NormalizedSeiFrame] = []
    # Normal
    frames.extend([_frame(i) for i in range(0, 18)])
    # Harsh brake segment
    frames.extend([_frame(i, ax=-3.0, brake=True) for i in range(18, 36)])
    # Harsh accel segment
    frames.extend([_frame(i, ax=3.1) for i in range(36, 54)])
    # Harsh turn segment
    frames.extend([_frame(i, ay=2.2, steer=35.0) for i in range(54, 72)])

    events = detect_easy_events(frames, thresholds=EasyEventThresholds(source_fps=36.0))
    event_types = [event.event_type for event in events]

    assert "harsh_brake" in event_types
    assert "harsh_accel" in event_types
    assert "harsh_turn" in event_types
    assert "aggressive_driving" in event_types
