from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from sqlalchemy import select

from shared_db.models import Event, Job, ObjectDetection, SeiFrame, Video
from shared_vision import DetectedBox, DetectedFrame, VideoDetectionBatch
from worker_app.config import get_settings
from worker_app.db import get_session_factory, init_database
from worker_app.tasks import process_video


def _fake_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for frame in range(0, 36):
        rows.append(
            {
                "frame_seq_no": frame,
                "vehicle_speed_mps": 8.0,
                "steering_wheel_angle": 2.0,
                "linear_acceleration_mps2_x": 0.0,
                "linear_acceleration_mps2_y": 0.0,
                "linear_acceleration_mps2_z": 0.0,
                "brake_applied": False,
                "accelerator_pedal_position": 0.2,
                "blinker_on_left": False,
                "blinker_on_right": False,
                "gear_state": "GEAR_DRIVE",
                "heading_deg": float(frame),
                "autopilot_state": "NONE",
                "latitude_deg": 47.6205,
                "longitude_deg": -122.3493,
            }
        )

    for frame in range(36, 56):
        rows.append(
            {
                "frame_seq_no": frame,
                "vehicle_speed_mps": 9.0,
                "steering_wheel_angle": 4.0,
                "linear_acceleration_mps2_x": -3.0,
                "linear_acceleration_mps2_y": 0.0,
                "linear_acceleration_mps2_z": 0.0,
                "brake_applied": True,
                "accelerator_pedal_position": 0.0,
                "blinker_on_left": False,
                "blinker_on_right": False,
                "gear_state": "GEAR_DRIVE",
                "heading_deg": float(frame),
                "autopilot_state": "NONE",
                "latitude_deg": 47.6205,
                "longitude_deg": -122.3493,
            }
        )

    for frame in range(56, 76):
        rows.append(
            {
                "frame_seq_no": frame,
                "vehicle_speed_mps": 10.0,
                "steering_wheel_angle": 3.0,
                "linear_acceleration_mps2_x": 3.1,
                "linear_acceleration_mps2_y": 0.0,
                "linear_acceleration_mps2_z": 0.0,
                "brake_applied": False,
                "accelerator_pedal_position": 0.8,
                "blinker_on_left": False,
                "blinker_on_right": False,
                "gear_state": "GEAR_DRIVE",
                "heading_deg": float(frame),
                "autopilot_state": "NONE",
                "latitude_deg": 47.6205,
                "longitude_deg": -122.3493,
            }
        )

    for frame in range(76, 96):
        rows.append(
            {
                "frame_seq_no": frame,
                "vehicle_speed_mps": 11.0,
                "steering_wheel_angle": 35.0,
                "linear_acceleration_mps2_x": 0.0,
                "linear_acceleration_mps2_y": 2.2,
                "linear_acceleration_mps2_z": 0.0,
                "brake_applied": False,
                "accelerator_pedal_position": 0.3,
                "blinker_on_left": False,
                "blinker_on_right": False,
                "gear_state": "GEAR_DRIVE",
                "heading_deg": float(frame),
                "autopilot_state": "NONE",
                "latitude_deg": 47.6205,
                "longitude_deg": -122.3493,
            }
        )

    lane_heading_deg = 95.0
    for frame in range(96, 124):
        lane_heading_deg += 0.23
        rows.append(
            {
                "frame_seq_no": frame,
                "vehicle_speed_mps": 15.0,
                "steering_wheel_angle": 10.0,
                "linear_acceleration_mps2_x": 0.5,
                "linear_acceleration_mps2_y": 0.9,
                "linear_acceleration_mps2_z": 0.0,
                "brake_applied": False,
                "accelerator_pedal_position": 0.4,
                "blinker_on_left": False,
                "blinker_on_right": False,
                "gear_state": "GEAR_DRIVE",
                "heading_deg": lane_heading_deg,
                "autopilot_state": "NONE",
                "latitude_deg": 47.6206,
                "longitude_deg": -122.3494,
            }
        )

    return rows


def test_process_video_persists_sei_and_events(monkeypatch, tmp_path: Path) -> None:
    db_file = tmp_path / "worker.sqlite"
    artifacts_dir = tmp_path / "artifacts"
    video_path = tmp_path / "input.mp4"
    video_path.write_bytes(b"fake mp4 bytes")

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("PROCESSING_ARTIFACTS_DIR", artifacts_dir.as_posix())
    monkeypatch.setenv("SEI_SOURCE_FPS", "36")
    monkeypatch.setenv("AUTO_CREATE_DB_SCHEMA", "true")

    get_settings.cache_clear()
    get_session_factory.cache_clear()
    init_database()
    _, session_factory = get_session_factory()

    with session_factory() as session:
        session.add(
            Video(
                video_id="video-1",
                source_filename="input.mp4",
                storage_path=video_path.as_posix(),
                status="processing",
                duration_sec=0.0,
                fps=0.0,
                has_embedded_sei=False,
                all_tags=[],
                metadata_json={},
                processing_version="m1-v1",
            )
        )
        session.add(
            Job(
                job_id="job-1",
                video_id="video-1",
                status="queued",
                message="queued",
            )
        )
        session.commit()

    def fake_check_video_has_sei(_: str, dashcam_pb2_module: object | None = None) -> bool:
        _ = dashcam_pb2_module
        return True

    def fake_extract_sei_from_video(_: str, dashcam_pb2_module: object | None = None) -> list[dict[str, object]]:
        _ = dashcam_pb2_module
        return _fake_rows()

    monkeypatch.setattr(
        "worker_app.tasks._load_sei_extractors",
        lambda: (fake_check_video_has_sei, fake_extract_sei_from_video, None),
    )
    monkeypatch.setattr(
        "worker_app.tasks.enrich_frames_with_speed_limits",
        lambda frames, **_: [replace(frame, speed_limit_mps=10.0) for frame in frames],
    )
    monkeypatch.setattr(
        "worker_app.tasks.run_video_object_detection",
        lambda *_args, **_kwargs: VideoDetectionBatch(
            source_fps=36.0,
            frame_count=144,
            sample_interval_frames=18,
            sampled_fps=2.0,
            input_width=640,
            input_height=480,
            confidence_threshold=0.3,
            model_name="yolo26n.pt",
            inference_dtype="fp16",
            frames=[
                DetectedFrame(
                    frame_seq_no=18,
                    timestamp_sec=0.5,
                    detections=[
                        DetectedBox(
                            class_name="car",
                            confidence=0.95,
                            x1=270.0,
                            y1=240.0,
                            x2=370.0,
                            y2=360.0,
                        )
                    ],
                ),
                DetectedFrame(
                    frame_seq_no=36,
                    timestamp_sec=1.0,
                    detections=[
                        DetectedBox(
                            class_name="car",
                            confidence=0.96,
                            x1=270.0,
                            y1=235.0,
                            x2=370.0,
                            y2=380.0,
                        )
                    ],
                ),
                DetectedFrame(
                    frame_seq_no=54,
                    timestamp_sec=1.5,
                    detections=[
                        DetectedBox(
                            class_name="car",
                            confidence=0.97,
                            x1=272.0,
                            y1=235.0,
                            x2=372.0,
                            y2=420.0,
                        ),
                        DetectedBox(
                            class_name="stop sign",
                            confidence=0.92,
                            x1=300.0,
                            y1=305.0,
                            x2=340.0,
                            y2=430.0,
                        ),
                    ],
                ),
                DetectedFrame(
                    frame_seq_no=72,
                    timestamp_sec=2.0,
                    detections=[
                        DetectedBox(
                            class_name="car",
                            confidence=0.98,
                            x1=275.0,
                            y1=240.0,
                            x2=375.0,
                            y2=450.0,
                        ),
                        DetectedBox(
                            class_name="person",
                            confidence=0.93,
                            x1=302.0,
                            y1=260.0,
                            x2=340.0,
                            y2=455.0,
                        ),
                    ],
                ),
            ],
        ),
    )
    monkeypatch.setattr(
        "worker_app.tasks._extract_first_frame_thumbnail",
        lambda _video_path, output_path: output_path.write_bytes(b"jpg") is not None,
    )

    result = process_video(
        job_id="job-1",
        video_id="video-1",
        storage_path=video_path.as_posix(),
        source_filename="input.mp4",
    )

    assert result["status"] == "completed"

    with session_factory() as session:
        job = session.scalar(select(Job).where(Job.job_id == "job-1"))
        video = session.scalar(select(Video).where(Video.video_id == "video-1"))
        events = session.scalars(select(Event).where(Event.video_id == "video-1")).all()
        object_detections = session.scalars(select(ObjectDetection).where(ObjectDetection.video_id == "video-1")).all()
        sei_frames = session.scalars(select(SeiFrame).where(SeiFrame.video_id == "video-1")).all()

    assert job is not None and job.status == "completed"
    assert job is not None and job.progress_pct == 100.0
    assert video is not None and video.status == "completed"
    assert len(sei_frames) > 0
    assert len(events) > 0
    assert len(object_detections) == 6
    assert result["object_detection_count"] == 6
    event_types = {event.event_type for event in events}
    assert {
        "harsh_brake",
        "harsh_accel",
        "harsh_turn",
        "lane_departure",
        "severe_speeding",
        "following_distance",
        "tailgating",
        "fcw_warning",
        "collision_warning",
        "near_collision",
        "near_pedestrian_collision",
        "object_in_lane",
        "vru_at_risk",
    }.issubset(event_types)
    assert all(frame.speed_limit_mps == 10.0 for frame in sei_frames)
    assert video is not None
    metadata = video.metadata_json or {}
    assert metadata["object_detection_model"] == "yolo26n.pt"
    assert metadata["object_detection_sample_interval_frames"] == 18
    assert metadata["object_detection_count"] == 6
    assert metadata["tailgating_event_count"] >= 1
    assert metadata["near_collision_event_count"] >= 1
    assert metadata["review_export_filename"] == "review_export.json"
    assert metadata["major_events"][0]["event_type"] in event_types
    assert "processing_step_durations_sec" in metadata
    assert (artifacts_dir / "video-1" / "sei_frames.csv").exists()
    assert (artifacts_dir / "video-1" / "events.json").exists()
    assert (artifacts_dir / "video-1" / "object_detections.json").exists()
    assert (artifacts_dir / "video-1" / "review_export.json").exists()
    assert (artifacts_dir / "video-1" / "first_frame.jpg").exists()
