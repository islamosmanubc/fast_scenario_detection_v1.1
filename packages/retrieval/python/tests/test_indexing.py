from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from shared_db.models import Base, Video
from shared_retrieval import (
    build_visualization_response,
    build_zvec_event_vector_database,
    find_similar_event_windows,
    rebuild_embedding_index,
)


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


def _append_review_event(
    artifacts_dir: Path,
    *,
    video_id: str,
    event_id: str,
    event_type: str,
    start_time_sec: float,
    end_time_sec: float,
) -> None:
    review_path = artifacts_dir / video_id / "review_export.json"
    payload = json.loads(review_path.read_text(encoding="utf-8"))
    event = dict(payload["events"][0])
    event.update(
        {
            "event_id": event_id,
            "event_type": event_type,
            "start_frame": int(start_time_sec * 36),
            "end_frame": int(end_time_sec * 36),
            "start_time_sec": start_time_sec,
            "end_time_sec": end_time_sec,
            "tags": [event_type],
            "summary": f"{event_type} synthetic event",
        }
    )
    payload["events"].append(event)

    timeline_event = dict(payload["timeline"]["events"][0])
    timeline_event.update(
        {
            "event_id": f"timeline-{event_id}",
            "event_type": event_type,
            "start_frame": int(start_time_sec * 36),
            "end_frame": int(end_time_sec * 36),
            "start_time_sec": start_time_sec,
            "end_time_sec": end_time_sec,
            "summary": f"{event_type} synthetic event",
        }
    )
    payload["timeline"]["events"].append(timeline_event)

    major_event = dict(payload["major_events"][0])
    major_event.update(
        {
            "event_id": event_id,
            "event_type": event_type,
            "start_time_sec": start_time_sec,
            "end_time_sec": end_time_sec,
            "summary": f"{event_type} synthetic event",
        }
    )
    payload["major_events"].append(major_event)
    review_path.write_text(json.dumps(payload), encoding="utf-8")


def _set_review_duration(artifacts_dir: Path, *, video_id: str, duration_sec: float) -> None:
    review_path = artifacts_dir / video_id / "review_export.json"
    payload = json.loads(review_path.read_text(encoding="utf-8"))
    payload["video"]["duration_sec"] = duration_sec
    payload["timeline"]["duration_sec"] = duration_sec
    payload["timeline"]["frame_count"] = int(duration_sec * 36)
    review_path.write_text(json.dumps(payload), encoding="utf-8")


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

        visualization = build_visualization_response(session, artifacts_dir=artifacts_dir)
        assert visualization.total_videos == 3
        assert len(visualization.video_points) == 3
        assert len(visualization.event_points) == 0
        assert len(visualization.time_series_points) == 0
        assert visualization.points == visualization.video_points
        assert all(point.point_type == "video" for point in visualization.points)
        assert all(point.cluster_id is not None for point in visualization.points)

        _append_review_event(
            artifacts_dir,
            video_id="video-1",
            event_id="cosmos-only-event-video-1",
            event_type="harsh_turn",
            start_time_sec=1.2,
            end_time_sec=1.8,
        )
        partial_cache = {
            "version": "event-model-embeddings/v2",
            "video_id": "video-1",
            "window_sec": 8.0,
            "chronos_model": "amazon/chronos-2",
            "chronos_pooling": "mean_variates_tokens",
            "cosmos_model": "nvidia/Cosmos-Embed1-448p",
            "cosmos_frames_per_window": 8,
            "events": [
                {
                    "event_id": "event-video-1",
                    "chronos_vector": [0.1] * 768,
                    "cosmos_vector": [0.2] * 768,
                },
                {
                    "event_id": "cosmos-only-event-video-1",
                    "cosmos_vector": [0.3] * 768,
                },
            ],
        }
        (artifacts_dir / "video-1" / "event_model_embeddings.json").write_text(
            json.dumps(partial_cache),
            encoding="utf-8",
        )
        partial_visualization = build_visualization_response(session, artifacts_dir=artifacts_dir)
        assert len(partial_visualization.event_points) == 1
        assert len(partial_visualization.time_series_points) == 1
        assert {point.embedding_model for point in partial_visualization.event_points} == {
            "nvidia/Cosmos-Embed1-448p · 8 frames/window"
        }
        assert {point.embedding_model for point in partial_visualization.time_series_points} == {
            "amazon/chronos-2 · mean pooling"
        }
        assert partial_visualization.event_points[0].event_id == "event-video-1"
        assert partial_visualization.time_series_points[0].event_id == "event-video-1"

        _append_review_event(
            artifacts_dir,
            video_id="video-1",
            event_id="self-event-video-1",
            event_type="lane_departure",
            start_time_sec=4.0,
            end_time_sec=5.0,
        )
        _append_review_event(
            artifacts_dir,
            video_id="video-2",
            event_id="event-video-2-overlap",
            event_type="speeding",
            start_time_sec=2.4,
            end_time_sec=3.4,
        )
        _set_review_duration(artifacts_dir, video_id="video-2", duration_sec=30.0)
        _append_review_event(
            artifacts_dir,
            video_id="video-2",
            event_id="event-video-2-late",
            event_type="speeding",
            start_time_sec=24.0,
            end_time_sec=25.0,
        )
        (artifacts_dir / "video-1" / "event_model_embeddings.json").write_text(
            json.dumps(
                {
                    **partial_cache,
                    "events": [
                        {
                            "event_id": "event-video-1",
                            "chronos_vector": [0.1] * 768,
                            "cosmos_vector": [0.2] * 768,
                        },
                        {
                            "event_id": "self-event-video-1",
                            "chronos_vector": [0.1] * 768,
                            "cosmos_vector": [0.2] * 768,
                        },
                        {
                            "event_id": "cosmos-only-event-video-1",
                            "cosmos_vector": [0.3] * 768,
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        video_2_cache = {
            **partial_cache,
            "video_id": "video-2",
            "events": [
                {
                    "event_id": "event-video-2",
                    "chronos_vector": [0.1] * 768,
                    "cosmos_vector": [0.2] * 768,
                },
                {
                    "event_id": "event-video-2-overlap",
                    "chronos_vector": [0.1] * 768,
                    "cosmos_vector": [0.2] * 768,
                },
                {
                    "event_id": "event-video-2-late",
                    "chronos_vector": [0.1] * 768,
                    "cosmos_vector": [0.2] * 768,
                },
            ],
        }
        (artifacts_dir / "video-2" / "event_model_embeddings.json").write_text(
            json.dumps(video_2_cache),
            encoding="utf-8",
        )
        zvec_result = build_zvec_event_vector_database(artifacts_dir)
        if zvec_result["status"] == "completed":
            assert zvec_result["event_documents"] == 5
            assert zvec_result["chronos_documents"] == 5
            assert zvec_result["cosmos_documents"] == 5
            assert zvec_result["multi_vector_documents"] == 5
            assert zvec_result["cosmos_available_windows"] == 6
            assert zvec_result["unindexed_cosmos_only_windows"] == 1

        event_matches = find_similar_event_windows(
            session,
            video_id="video-1",
            event_id="event-video-1",
            point_type="event",
            artifacts_dir=artifacts_dir,
            limit=8,
        )
        assert len(event_matches) == 1
        assert event_matches[0].point_id == "event:event-video-2"
        assert event_matches[0].event_id == "event-video-2"
        assert event_matches[0].event_type == "speeding"
        assert all(match.video_id != "video-1" for match in event_matches)
        assert {match.video_id for match in event_matches} == {"video-2"}

        time_series_matches = find_similar_event_windows(
            session,
            video_id="video-1",
            event_id="event-video-1",
            point_type="time_series",
            artifacts_dir=artifacts_dir,
            limit=8,
        )
        assert len(time_series_matches) == 1
        assert time_series_matches[0].point_id == "time:event-video-2"
        assert time_series_matches[0].event_id == "event-video-2"
        assert all(match.video_id != "video-1" for match in time_series_matches)

        if zvec_result["status"] == "completed":
            multi_vector_matches = find_similar_event_windows(
                session,
                video_id="video-1",
                event_id="event-video-1",
                point_type="multi_vector",
                artifacts_dir=artifacts_dir,
                limit=8,
            )
            assert len(multi_vector_matches) == 1
            assert multi_vector_matches[0].point_id == "event:event-video-2"
            assert multi_vector_matches[0].event_id == "event-video-2"
            assert "RRF" in str(multi_vector_matches[0].embedding_model)
