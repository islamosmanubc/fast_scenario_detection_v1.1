from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient

from app import config as app_config
from app.db import session as db_session
from app.main import app
from shared_db.models import Event, Job, ObjectDetection, SeiFrame, Video


def test_upload_to_review_flow(monkeypatch, tmp_path: Path) -> None:
    db_path = tmp_path / "api.sqlite"
    storage_dir = tmp_path / "storage"

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    monkeypatch.setenv("OBJECT_STORAGE_ROOT_DIR", storage_dir.as_posix())
    monkeypatch.setenv("AUTO_CREATE_DB_SCHEMA", "true")

    app_config.get_settings.cache_clear()
    db_session._session_factory.cache_clear()  # type: ignore[attr-defined]
    db_session.init_database()

    def fake_dispatch(job_id: str, video_id: str, storage_path: str, source_filename: str) -> str:
        _, session_factory = db_session._session_factory()  # type: ignore[attr-defined]
        with session_factory() as session:
            video = session.get(Video, video_id)
            job = session.get(Job, job_id)
            assert video is not None
            assert job is not None

            session.add(
                SeiFrame(
                    video_id=video_id,
                    frame_seq_no=0,
                    timestamp_sec=0.0,
                    vehicle_speed_mps=8.0,
                    steering_wheel_angle=4.0,
                    linear_acceleration_mps2_x=0.0,
                    linear_acceleration_mps2_y=0.0,
                    linear_acceleration_mps2_z=0.0,
                    brake_applied=False,
                    accelerator_pedal_position=0.2,
                    blinker_on_left=False,
                    blinker_on_right=False,
                    gear_state="GEAR_DRIVE",
                    heading_deg=0.0,
                    autopilot_state="NONE",
                    latitude_deg=None,
                    longitude_deg=None,
                    speed_limit_mps=13.4,
                    raw_payload={},
                )
            )
            session.add(
                Event(
                    event_id=str(uuid4()),
                    video_id=video_id,
                    event_type="harsh_turn",
                    start_frame=0,
                    end_frame=8,
                    start_time_sec=0.0,
                    end_time_sec=0.22,
                    confidence=0.82,
                    severity="medium",
                    tags=["harsh_turn"],
                    summary="Harsh turn detected from synthetic test dispatch.",
                    numeric_evidence={"peak_steering_wheel_angle_deg": 33.2},
                )
            )
            session.add(
                ObjectDetection(
                    video_id=video_id,
                    frame_seq_no=18,
                    timestamp_sec=0.5,
                    class_name="car",
                    confidence=0.91,
                    x1=10.0,
                    y1=20.0,
                    x2=110.0,
                    y2=140.0,
                    input_width=640,
                    input_height=480,
                    model_name="yolo26n.pt",
                    inference_dtype="fp16",
                )
            )

            video.source_filename = source_filename
            video.storage_path = storage_path
            video.status = "completed"
            video.fps = 36.0
            video.duration_sec = 0.22
            video.has_embedded_sei = True
            video.all_tags = ["harsh_turn"]
            video.metadata_json = {
                "sei_frame_count": 1,
                "easy_event_count": 1,
                "source_video_fps": 36.0,
                "source_video_frame_count": 72,
                "object_detection_model": "yolo26n.pt",
                "object_detection_sample_interval_frames": 18,
                "object_detection_sampled_fps": 2.0,
                "object_detection_input_width": 640,
                "object_detection_input_height": 480,
                "object_detection_confidence_threshold": 0.3,
                "object_detection_inference_dtype": "fp16",
            }

            job.status = "completed"
            job.message = "Synthetic completion from integration test"
            job.progress_pct = 100.0
            session.commit()
        return "fake-task-id"

    monkeypatch.setattr("app.api.routes.videos.dispatch_video_processing", fake_dispatch)

    client = TestClient(app)
    upload_response = client.post(
        "/api/videos/upload",
        files={"file": ("sample.mp4", b"fake-video-content", "video/mp4")},
    )

    assert upload_response.status_code == 200
    payload = upload_response.json()
    video_id = payload["video_id"]
    job_id = payload["job_id"]

    job_response = client.get(f"/api/jobs/{job_id}")
    assert job_response.status_code == 200
    assert job_response.json()["status"] == "completed"
    assert job_response.json()["progress_pct"] == 100.0

    video_response = client.get(f"/api/videos/{video_id}")
    assert video_response.status_code == 200
    assert video_response.json()["status"] == "completed"
    assert video_response.json()["has_embedded_sei"] is True

    events_response = client.get(f"/api/videos/{video_id}/events")
    assert events_response.status_code == 200
    assert len(events_response.json()) == 1
    assert events_response.json()[0]["event_type"] == "harsh_turn"

    timeline_response = client.get(f"/api/videos/{video_id}/timeline")
    assert timeline_response.status_code == 200
    assert timeline_response.json()["events"][0]["event_type"] == "harsh_turn"

    sei_frames_response = client.get(f"/api/videos/{video_id}/sei-frames")
    assert sei_frames_response.status_code == 200
    assert sei_frames_response.json()[0]["speed_limit_mps"] == 13.4

    object_detections_response = client.get(f"/api/videos/{video_id}/object-detections")
    assert object_detections_response.status_code == 200
    assert object_detections_response.json()["model_name"] == "yolo26n.pt"
    assert object_detections_response.json()["frames"][0]["detections"][0]["class_name"] == "car"

    asset_response = client.get(f"/api/videos/{video_id}/asset")
    assert asset_response.status_code == 200
    assert asset_response.content == b"fake-video-content"
