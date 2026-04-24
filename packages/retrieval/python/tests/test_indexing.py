from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from shared_db.models import Base, Video
from shared_retrieval import build_visualization_response, rebuild_embedding_index


def _build_review_export(video_id: str, event_type: str) -> dict[str, object]:
    return {
        "export_version": "review-export/v1",
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "video": {
            "video_id": video_id,
            "session_id": None,
            "source_filename": f"{event_type}.mp4",
            "storage_path": None,
            "duration_sec": 12.0,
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
            "video_id": video_id,
            "fps": 36.0,
            "frame_count": 432,
            "duration_sec": 12.0,
            "events": [
                {
                    "event_id": f"timeline-{video_id}",
                    "event_type": event_type,
                    "start_frame": 72,
                    "end_frame": 108,
                    "start_time_sec": 2.0,
                    "end_time_sec": 3.0,
                    "confidence": 0.87,
                    "severity": "high",
                    "summary": f"{event_type} synthetic event",
                }
            ],
        },
        "events": [
            {
                "event_id": f"event-{video_id}",
                "video_id": video_id,
                "event_type": event_type,
                "start_frame": 72,
                "end_frame": 108,
                "start_time_sec": 2.0,
                "end_time_sec": 3.0,
                "confidence": 0.87,
                "severity": "high",
                "tags": [event_type],
                "summary": f"{event_type} synthetic event",
                "numeric_evidence": {},
            }
        ],
        "sei_frames": [
            {
                "frame_seq_no": frame_seq_no,
                "timestamp_sec": frame_seq_no / 36.0,
                "vehicle_speed_mps": 14.0 if event_type == "speeding" else 11.0,
                "steering_wheel_angle": 9.0 if event_type == "lane_departure" else 2.0,
                "linear_acceleration_mps2_x": 0.2,
                "linear_acceleration_mps2_y": 0.3,
                "linear_acceleration_mps2_z": 0.0,
                "brake_applied": False,
                "accelerator_pedal_position": 0.3,
                "blinker_on_left": False,
                "blinker_on_right": False,
                "gear_state": "GEAR_DRIVE",
                "heading_deg": 0.0,
                "autopilot_state": "NONE",
                "latitude_deg": 47.0,
                "longitude_deg": -122.0,
                "speed_limit_mps": 12.0,
            }
            for frame_seq_no in range(0, 180, 18)
        ],
        "object_detections": {
            "video_id": video_id,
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
                            "x2": 120.0,
                            "y2": 210.0,
                        }
                    ],
                }
            ],
        },
        "major_events": [
            {
                "event_id": f"event-{video_id}",
                "event_type": event_type,
                "severity": "high",
                "confidence": 0.87,
                "difficulty_rank": 3,
                "start_time_sec": 2.0,
                "end_time_sec": 3.0,
                "summary": f"{event_type} synthetic event",
            }
        ],
    }


def test_rebuild_embedding_index_and_visualization(tmp_path: Path) -> None:
    artifacts_dir = tmp_path / "artifacts"
    engine = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(engine)

    with Session(engine) as session:
        for video_id, event_type in [("video-1", "lane_departure"), ("video-2", "speeding"), ("video-3", "lane_departure")]:
            session.add(
                Video(
                    video_id=video_id,
                    session_id=None,
                    source_filename=f"{video_id}.mp4",
                    storage_path=f"{video_id}.mp4",
                    status="completed",
                    duration_sec=12.0,
                    fps=36.0,
                    has_embedded_sei=True,
                    all_tags=[event_type],
                    metadata_json={"review_export_filename": "review_export.json"},
                    processing_version="m2-yolo26-v2",
                )
            )
            review_dir = artifacts_dir / video_id
            review_dir.mkdir(parents=True, exist_ok=True)
            (review_dir / "review_export.json").write_text(json.dumps(_build_review_export(video_id, event_type)), encoding="utf-8")
        session.commit()

        result = rebuild_embedding_index(session, artifacts_dir=artifacts_dir)
        assert result.indexed_videos == 3
        assert result.skipped_videos == 0

        visualization = build_visualization_response(session)
        assert visualization.total_videos == 3
        assert len(visualization.points) == 3
        assert all(point.cluster_id is not None for point in visualization.points)
        assert any("Cluster" in label.label for label in visualization.labels)
