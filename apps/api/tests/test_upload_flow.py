from __future__ import annotations

import json
from datetime import datetime, timezone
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


def test_upload_folder_creates_processing_session_and_items(monkeypatch, tmp_path: Path) -> None:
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
                Event(
                    event_id=str(uuid4()),
                    video_id=video_id,
                    event_type="collision_warning",
                    start_frame=10,
                    end_frame=18,
                    start_time_sec=0.3,
                    end_time_sec=0.5,
                    confidence=0.91,
                    severity="high",
                    tags=["collision_warning"],
                    summary="Synthetic folder event",
                    numeric_evidence={"min_estimated_distance_m": 7.2},
                )
            )
            video.status = "completed"
            video.duration_sec = 1.0
            video.fps = 36.0
            video.has_embedded_sei = True
            video.all_tags = ["collision_warning"]
            video.metadata_json = {
                **(video.metadata_json or {}),
                "major_events": [
                    {
                        "event_id": f"major-{video_id}",
                        "event_type": "collision_warning",
                        "severity": "high",
                        "confidence": 0.91,
                        "difficulty_rank": 5,
                        "start_time_sec": 0.3,
                        "end_time_sec": 0.5,
                        "summary": "Synthetic folder event",
                    }
                ],
                "review_export_filename": "review_export.json",
            }
            job.status = "completed"
            job.progress_pct = 100.0
            job.message = f"Finished {source_filename}"
            session.commit()
        return "fake-folder-task-id"

    monkeypatch.setattr("app.api.routes.videos.dispatch_video_processing", fake_dispatch)

    client = TestClient(app)
    response = client.post(
        "/api/videos/upload-folder",
        files=[
            ("relative_paths", (None, "trip-01/front.mp4")),
            ("relative_paths", (None, "trip-01/rear.mp4")),
            ("display_name", (None, "trip-01")),
            ("files", ("front.mp4", b"video-1", "video/mp4")),
            ("files", ("rear.mp4", b"video-2", "video/mp4")),
        ],
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["total_videos"] == 2

    session_response = client.get(f"/api/processing-sessions/{payload['session_id']}")
    assert session_response.status_code == 200
    session_payload = session_response.json()
    assert session_payload["display_name"] == "trip-01"
    assert session_payload["status"] == "completed"
    assert session_payload["completed_videos"] == 2
    assert len(session_payload["items"]) == 2
    assert session_payload["items"][0]["relative_path"].startswith("trip-01/")
    assert session_payload["items"][0]["major_events"][0]["event_type"] == "collision_warning"


def test_queue_local_folder_uses_existing_video_files(monkeypatch, tmp_path: Path) -> None:
    db_path = tmp_path / "api.sqlite"
    storage_dir = tmp_path / "storage"
    local_folder = tmp_path / "front_videos"
    local_folder.mkdir()
    first_video = local_folder / "2026-04-07_09-57-16-front.mp4"
    second_video = local_folder / "2026-04-07_09-57-31-front.mp4"
    first_video.write_bytes(b"front-video-1")
    second_video.write_bytes(b"front-video-2")

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    monkeypatch.setenv("OBJECT_STORAGE_ROOT_DIR", storage_dir.as_posix())
    monkeypatch.setenv("AUTO_CREATE_DB_SCHEMA", "true")

    app_config.get_settings.cache_clear()
    db_session._session_factory.cache_clear()  # type: ignore[attr-defined]
    db_session.init_database()

    dispatched_storage_paths: list[str] = []

    def fake_dispatch(job_id: str, video_id: str, storage_path: str, source_filename: str) -> str:
        dispatched_storage_paths.append(storage_path)
        _, session_factory = db_session._session_factory()  # type: ignore[attr-defined]
        with session_factory() as session:
            video = session.get(Video, video_id)
            job = session.get(Job, job_id)
            assert video is not None
            assert job is not None

            video.status = "completed"
            video.duration_sec = 1.0
            video.fps = 36.0
            video.has_embedded_sei = True
            video.all_tags = ["harsh_turn"]
            video.metadata_json = {
                **(video.metadata_json or {}),
                "review_export_filename": "review_export.json",
            }
            job.status = "completed"
            job.progress_pct = 100.0
            job.message = f"Finished {source_filename}"
            session.commit()
        return "fake-local-folder-task-id"

    monkeypatch.setattr("app.api.routes.videos.dispatch_video_processing", fake_dispatch)

    client = TestClient(app)
    response = client.post(
        "/api/videos/queue-local-folder",
        json={
            "folder_path": local_folder.as_posix(),
            "display_name": "front_videos",
            "recursive": True,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["total_videos"] == 2

    session_response = client.get(f"/api/processing-sessions/{payload['session_id']}")
    assert session_response.status_code == 200
    session_payload = session_response.json()
    assert session_payload["display_name"] == "front_videos"
    assert session_payload["status"] == "completed"
    assert len(session_payload["items"]) == 2
    assert {item["relative_path"] for item in session_payload["items"]} == {
        "2026-04-07_09-57-16-front.mp4",
        "2026-04-07_09-57-31-front.mp4",
    }
    assert dispatched_storage_paths == [str(first_video.resolve()), str(second_video.resolve())]

    video_id = session_payload["items"][0]["video_id"]
    asset_response = client.get(f"/api/videos/{video_id}/asset")
    assert asset_response.status_code == 200
    assert asset_response.content in {b"front-video-1", b"front-video-2"}

    duplicate_response = client.post(
        "/api/videos/queue-local-folder",
        json={
            "folder_path": local_folder.as_posix(),
            "display_name": "front_videos_again",
            "recursive": True,
        },
    )
    assert duplicate_response.status_code == 409
    assert duplicate_response.json()["detail"] == (
        "No new videos queued; skipped 2 already queued or processed local videos."
    )
    assert dispatched_storage_paths == [str(first_video.resolve()), str(second_video.resolve())]


def test_queue_local_folder_accepts_symlinked_video_files(monkeypatch, tmp_path: Path) -> None:
    db_path = tmp_path / "api.sqlite"
    storage_dir = tmp_path / "storage"
    source_folder = tmp_path / "downloads" / "2026-04-07_09-57-16-front"
    links_folder = tmp_path / "front_videos_links"
    source_folder.mkdir(parents=True)
    links_folder.mkdir()
    source_video = source_folder / "2026-04-07_09-57-16-front.mp4"
    linked_video = links_folder / source_video.name
    source_video.write_bytes(b"front-video")
    linked_video.symlink_to(source_video)

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    monkeypatch.setenv("OBJECT_STORAGE_ROOT_DIR", storage_dir.as_posix())
    monkeypatch.setenv("AUTO_CREATE_DB_SCHEMA", "true")

    app_config.get_settings.cache_clear()
    db_session._session_factory.cache_clear()  # type: ignore[attr-defined]
    db_session.init_database()

    dispatched_storage_paths: list[str] = []

    def fake_dispatch(job_id: str, video_id: str, storage_path: str, source_filename: str) -> str:
        dispatched_storage_paths.append(storage_path)
        _, session_factory = db_session._session_factory()  # type: ignore[attr-defined]
        with session_factory() as session:
            video = session.get(Video, video_id)
            job = session.get(Job, job_id)
            assert video is not None
            assert job is not None

            video.status = "completed"
            video.duration_sec = 1.0
            video.fps = 36.0
            video.has_embedded_sei = True
            video.all_tags = ["harsh_turn"]
            video.metadata_json = {
                **(video.metadata_json or {}),
                "review_export_filename": "review_export.json",
            }
            job.status = "completed"
            job.progress_pct = 100.0
            job.message = f"Finished {source_filename}"
            session.commit()
        return "fake-symlink-folder-task-id"

    monkeypatch.setattr("app.api.routes.videos.dispatch_video_processing", fake_dispatch)

    client = TestClient(app)
    response = client.post(
        "/api/videos/queue-local-folder",
        json={
            "folder_path": links_folder.as_posix(),
            "display_name": "front_videos_links",
            "recursive": True,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["total_videos"] == 1

    session_response = client.get(f"/api/processing-sessions/{payload['session_id']}")
    assert session_response.status_code == 200
    session_payload = session_response.json()
    assert session_payload["items"][0]["relative_path"] == "2026-04-07_09-57-16-front.mp4"
    assert dispatched_storage_paths == [str(source_video.resolve())]

    video_id = session_payload["items"][0]["video_id"]
    asset_response = client.get(f"/api/videos/{video_id}/asset")
    assert asset_response.status_code == 200
    assert asset_response.content == b"front-video"


def test_import_review_json_creates_video_without_original_asset(monkeypatch, tmp_path: Path) -> None:
    db_path = tmp_path / "api.sqlite"
    storage_dir = tmp_path / "storage"
    artifacts_dir = tmp_path / "artifacts"

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    monkeypatch.setenv("OBJECT_STORAGE_ROOT_DIR", storage_dir.as_posix())
    monkeypatch.setenv("PROCESSING_ARTIFACTS_DIR", artifacts_dir.as_posix())
    monkeypatch.setenv("AUTO_CREATE_DB_SCHEMA", "true")

    app_config.get_settings.cache_clear()
    db_session._session_factory.cache_clear()  # type: ignore[attr-defined]
    db_session.init_database()

    client = TestClient(app)
    exported_review = {
        "export_version": "review-export/v1",
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "video": {
            "video_id": "exported-vid",
            "session_id": None,
            "source_filename": "exported.mp4",
            "storage_path": None,
            "duration_sec": 2.0,
            "fps": 36.0,
            "status": "completed",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "has_embedded_sei": True,
            "has_video_asset": True,
            "has_thumbnail_asset": False,
            "has_review_export": True,
            "all_tags": ["harsh_turn"],
            "metadata": {
                "processing_step_durations_sec": {
                    "extract_embedded_sei": 0.1,
                    "total_processing": 2.2,
                }
            },
        },
        "timeline": {
            "video_id": "exported-vid",
            "fps": 36.0,
            "frame_count": 72,
            "duration_sec": 2.0,
            "events": [
                {
                    "event_id": "timeline-event-1",
                    "event_type": "harsh_turn",
                    "start_frame": 10,
                    "end_frame": 18,
                    "start_time_sec": 0.3,
                    "end_time_sec": 0.5,
                    "confidence": 0.88,
                    "severity": "medium",
                    "summary": "Turn",
                }
            ],
        },
        "events": [
            {
                "event_id": "event-1",
                "video_id": "exported-vid",
                "event_type": "harsh_turn",
                "start_frame": 10,
                "end_frame": 18,
                "start_time_sec": 0.3,
                "end_time_sec": 0.5,
                "confidence": 0.88,
                "severity": "medium",
                "tags": ["harsh_turn"],
                "summary": "Turn",
                "numeric_evidence": {"peak_steering_wheel_angle_deg": 32.0},
            }
        ],
        "sei_frames": [
            {
                "frame_seq_no": 10,
                "timestamp_sec": 0.3,
                "vehicle_speed_mps": 10.0,
                "steering_wheel_angle": 12.0,
                "linear_acceleration_mps2_x": 0.0,
                "linear_acceleration_mps2_y": 1.2,
                "linear_acceleration_mps2_z": 0.0,
                "brake_applied": False,
                "accelerator_pedal_position": 0.2,
                "blinker_on_left": False,
                "blinker_on_right": False,
                "gear_state": "GEAR_DRIVE",
                "heading_deg": 1.0,
                "autopilot_state": "NONE",
                "latitude_deg": 47.0,
                "longitude_deg": -122.0,
                "speed_limit_mps": 13.4,
            }
        ],
        "object_detections": {
            "video_id": "exported-vid",
            "source_fps": 36.0,
            "sampled_fps": 2.0,
            "sample_interval_frames": 18,
            "input_width": 640,
            "input_height": 480,
            "confidence_threshold": 0.3,
            "model_name": "yolo26n.pt",
            "inference_dtype": "fp16",
            "frames": [
                {
                    "frame_seq_no": 18,
                    "timestamp_sec": 0.5,
                    "detections": [
                        {
                            "class_name": "car",
                            "confidence": 0.9,
                            "x1": 10.0,
                            "y1": 20.0,
                            "x2": 110.0,
                            "y2": 140.0,
                        }
                    ],
                }
            ],
        },
        "major_events": [
            {
                "event_id": "event-1",
                "event_type": "harsh_turn",
                "severity": "medium",
                "confidence": 0.88,
                "difficulty_rank": 1,
                "start_time_sec": 0.3,
                "end_time_sec": 0.5,
                "summary": "Turn",
            }
        ],
    }

    response = client.post(
        "/api/videos/import-review-json",
        files={"file": ("review.json", json.dumps(exported_review).encode("utf-8"), "application/json")},
    )

    assert response.status_code == 200
    video_id = response.json()["video_id"]

    video_response = client.get(f"/api/videos/{video_id}")
    assert video_response.status_code == 200
    assert video_response.json()["has_video_asset"] is False

    events_response = client.get(f"/api/videos/{video_id}/events")
    assert events_response.status_code == 200
    assert events_response.json()[0]["event_type"] == "harsh_turn"

    object_detections_response = client.get(f"/api/videos/{video_id}/object-detections")
    assert object_detections_response.status_code == 200
    assert object_detections_response.json()["frames"][0]["detections"][0]["class_name"] == "car"

    asset_response = client.get(f"/api/videos/{video_id}/asset")
    assert asset_response.status_code == 404

    export_response = client.get(f"/api/videos/{video_id}/review-export")
    assert export_response.status_code == 200


def test_retrieval_visualization_and_neighbors(monkeypatch, tmp_path: Path) -> None:
    db_path = tmp_path / "api.sqlite"
    storage_dir = tmp_path / "storage"
    artifacts_dir = tmp_path / "artifacts"

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    monkeypatch.setenv("OBJECT_STORAGE_ROOT_DIR", storage_dir.as_posix())
    monkeypatch.setenv("PROCESSING_ARTIFACTS_DIR", artifacts_dir.as_posix())
    monkeypatch.setenv("AUTO_CREATE_DB_SCHEMA", "true")

    app_config.get_settings.cache_clear()
    db_session._session_factory.cache_clear()  # type: ignore[attr-defined]
    db_session.init_database()

    def build_export(event_type: str, summary: str) -> dict[str, object]:
        return {
            "export_version": "review-export/v1",
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "video": {
                "video_id": f"exported-{event_type}",
                "session_id": None,
                "source_filename": f"{event_type}.mp4",
                "storage_path": None,
                "duration_sec": 10.0,
                "fps": 36.0,
                "status": "completed",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "has_embedded_sei": True,
                "has_video_asset": True,
                "has_thumbnail_asset": False,
                "has_review_export": True,
                "all_tags": [event_type],
                "metadata": {},
            },
            "timeline": {
                "video_id": f"exported-{event_type}",
                "fps": 36.0,
                "frame_count": 360,
                "duration_sec": 10.0,
                "events": [
                    {
                        "event_id": f"timeline-{event_type}",
                        "event_type": event_type,
                        "start_frame": 36,
                        "end_frame": 96,
                        "start_time_sec": 1.0,
                        "end_time_sec": 2.666,
                        "confidence": 0.88,
                        "severity": "high",
                        "summary": summary,
                    }
                ],
            },
            "events": [
                {
                    "event_id": f"event-{event_type}",
                    "video_id": f"exported-{event_type}",
                    "event_type": event_type,
                    "start_frame": 36,
                    "end_frame": 96,
                    "start_time_sec": 1.0,
                    "end_time_sec": 2.666,
                    "confidence": 0.88,
                    "severity": "high",
                    "tags": [event_type],
                    "summary": summary,
                    "numeric_evidence": {},
                }
            ],
            "sei_frames": [
                {
                    "frame_seq_no": frame_seq_no,
                    "timestamp_sec": frame_seq_no / 36.0,
                    "vehicle_speed_mps": 15.0 if event_type == "speeding" else 10.0,
                    "steering_wheel_angle": 14.0 if event_type == "lane_departure" else 2.0,
                    "linear_acceleration_mps2_x": 0.2,
                    "linear_acceleration_mps2_y": 0.4 if event_type == "lane_departure" else 0.1,
                    "linear_acceleration_mps2_z": 0.0,
                    "brake_applied": False,
                    "accelerator_pedal_position": 0.3,
                    "blinker_on_left": False,
                    "blinker_on_right": False,
                    "gear_state": "GEAR_DRIVE",
                    "heading_deg": 1.0,
                    "autopilot_state": "NONE",
                    "latitude_deg": 47.0,
                    "longitude_deg": -122.0,
                    "speed_limit_mps": 12.0,
                }
                for frame_seq_no in range(0, 180, 18)
            ],
            "object_detections": {
                "video_id": f"exported-{event_type}",
                "source_fps": 36.0,
                "sampled_fps": 2.0,
                "sample_interval_frames": 18,
                "input_width": 640,
                "input_height": 480,
                "confidence_threshold": 0.3,
                "model_name": "yolo26n.pt",
                "inference_dtype": "fp16",
                "frames": [
                    {
                        "frame_seq_no": 36,
                        "timestamp_sec": 1.0,
                        "detections": [
                            {
                                "class_name": "car",
                                "confidence": 0.91,
                                "x1": 10.0,
                                "y1": 20.0,
                                "x2": 110.0,
                                "y2": 220.0,
                            }
                        ],
                    }
                ],
            },
            "major_events": [
                {
                    "event_id": f"event-{event_type}",
                    "event_type": event_type,
                    "severity": "high",
                    "confidence": 0.88,
                    "difficulty_rank": 3,
                    "start_time_sec": 1.0,
                    "end_time_sec": 2.666,
                    "summary": summary,
                }
            ],
        }

    client = TestClient(app)
    imported_video_ids: list[str] = []
    for event_type, summary in [
        ("lane_departure", "Lane drift"),
        ("speeding", "Speed over posted limit"),
    ]:
        response = client.post(
            "/api/videos/import-review-json",
            files={"file": ("review.json", json.dumps(build_export(event_type, summary)).encode("utf-8"), "application/json")},
        )
        assert response.status_code == 200
        imported_video_ids.append(response.json()["video_id"])

    visualization_response = client.get("/api/retrieval/visualization")
    assert visualization_response.status_code == 200
    visualization_payload = visualization_response.json()
    assert visualization_payload["total_videos"] == 2
    assert {point["video_id"] for point in visualization_payload["points"]} == set(imported_video_ids)
    assert all(point["cluster_id"] is not None for point in visualization_payload["points"])
    assert any("Cluster" in label["label"] for label in visualization_payload["labels"])

    neighbors_response = client.get(f"/api/retrieval/videos/{imported_video_ids[0]}/neighbors?limit=4")
    assert neighbors_response.status_code == 200
    neighbors_payload = neighbors_response.json()
    assert len(neighbors_payload) == 1
    assert neighbors_payload[0]["video_id"] == imported_video_ids[1]

    rebuild_response = client.post("/api/retrieval/rebuild-index")
    assert rebuild_response.status_code == 200
    assert rebuild_response.json()["indexed_videos"] == 2
