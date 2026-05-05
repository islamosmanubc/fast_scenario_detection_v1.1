from __future__ import annotations

import csv
import json
import sys
import time
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from ml_core import (
    EasyEventThresholds,
    LaneDepartureThresholds,
    ObjectSafetyThresholds,
    SpeedingThresholds,
    detect_easy_events,
    detect_lane_departure_events,
    detect_object_safety_events,
    detect_speeding_events,
    normalize_sei_rows,
    synchronize_frames,
)
from sqlalchemy import delete, select
from worker_app.celery_app import celery_app
from worker_app.config import get_settings
from worker_app.db import get_session_factory, init_database
from worker_app.object_detection import run_video_object_detection
from worker_app.speed_limits import enrich_frames_with_speed_limits

from shared_db.models import Event, Job, ObjectDetection, ProcessingSession, SeiFrame, Video
from shared_retrieval import index_review_export
from shared_schemas import (
    EventRecord,
    MajorEventSummary,
    ObjectDetectionBox,
    ObjectDetectionFrame,
    ReviewExportData,
    SEIFrame as SEIFrameSchema,
    TimelineEvent,
    VideoObjectDetections,
    VideoRecord,
    VideoTimeline,
)
from shared_vision import VideoDetectionBatch


def _repo_root() -> Path:
    # apps/worker/worker_app/tasks.py -> repo root
    return Path(__file__).resolve().parents[3]


def _load_sei_extractors() -> tuple[object, object, object | None]:
    root = _repo_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from services.sei_extraction.sei_runtime.mp4_sei import check_video_has_sei, extract_sei_from_video

    dashcam_pb2 = None
    try:
        from services.sei_extraction.sei_runtime import dashcam_pb2 as imported_dashcam_pb2

        dashcam_pb2 = imported_dashcam_pb2
    except Exception:
        dashcam_pb2 = None

    return check_video_has_sei, extract_sei_from_video, dashcam_pb2


def _resolve_input_video_path(storage_path: str) -> Path:
    path = Path(storage_path)
    if path.is_absolute():
        return path
    candidates = [
        (_repo_root() / path).resolve(),
        (_repo_root() / "apps" / "api" / path).resolve(),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _artifact_paths(video_id: str) -> tuple[Path, Path, Path, Path, Path]:
    settings = get_settings()
    base = Path(settings.PROCESSING_ARTIFACTS_DIR) / video_id
    base.mkdir(parents=True, exist_ok=True)
    return (
        base / "sei_frames.csv",
        base / "events.json",
        base / "object_detections.json",
        base / "review_export.json",
        base / "first_frame.jpg",
    )


def _event_model_build_status_path() -> Path:
    settings = get_settings()
    artifacts_dir = Path(settings.PROCESSING_ARTIFACTS_DIR)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    return artifacts_dir / ".event_model_embeddings_build_status.json"


def _write_event_model_build_status(payload: dict[str, object]) -> None:
    now = datetime.now(timezone.utc).isoformat()
    existing: dict[str, object] = {}
    status_path = _event_model_build_status_path()
    if status_path.exists():
        try:
            loaded = json.loads(status_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except Exception:  # noqa: BLE001
            existing = {}

    next_payload = {
        **existing,
        **payload,
        "updated_at": now,
    }
    if "started_at" not in next_payload:
        next_payload["started_at"] = now
    status_path.write_text(json.dumps(next_payload, indent=2), encoding="utf-8")


_EVENT_DIFFICULTY_RANKS: dict[str, int] = {
    "near_pedestrian_collision": 5,
    "near_collision": 5,
    "collision_warning": 5,
    "fcw_warning": 5,
    "vru_at_risk": 5,
    "tailgating": 4,
    "object_in_lane": 4,
    "following_distance": 4,
    "severe_speeding": 3,
    "lane_departure": 3,
    "signaled_lane_departure": 3,
    "speeding": 2,
    "aggressive_driving": 2,
    "harsh_brake": 1,
    "harsh_accel": 1,
    "harsh_turn": 1,
}
_SEVERITY_RANKS: dict[str, int] = {"critical": 4, "high": 3, "medium": 2, "low": 1}


def _touch_session(session_id: str | None) -> None:
    if not session_id:
        return

    _, session_factory = get_session_factory()
    with session_factory() as session:
        processing_session = session.scalar(select(ProcessingSession).where(ProcessingSession.session_id == session_id))
        if processing_session is None:
            return
        processing_session.updated_at = datetime.now(timezone.utc)
        session.commit()


def _extract_first_frame_thumbnail(video_path: Path, output_path: Path) -> bool:
    import cv2

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return False

    try:
        ok, frame = capture.read()
        if not ok or frame is None:
            return False
        output_path.parent.mkdir(parents=True, exist_ok=True)
        return bool(cv2.imwrite(str(output_path), frame))
    finally:
        capture.release()


def _build_major_event_summaries(events: list[Event]) -> list[dict[str, object]]:
    sorted_events = sorted(
        events,
        key=lambda event: (
            -_EVENT_DIFFICULTY_RANKS.get(event.event_type, 0),
            -_SEVERITY_RANKS.get(event.severity, 0),
            -event.confidence,
            event.start_time_sec,
        ),
    )
    summaries: list[dict[str, object]] = []
    for event in sorted_events[:5]:
        summaries.append(
            MajorEventSummary(
                event_id=event.event_id,
                event_type=event.event_type,
                severity=event.severity,  # type: ignore[arg-type]
                confidence=event.confidence,
                difficulty_rank=_EVENT_DIFFICULTY_RANKS.get(event.event_type, 0),
                start_time_sec=event.start_time_sec,
                end_time_sec=event.end_time_sec,
                summary=event.summary,
            ).model_dump(mode="json")
        )
    return summaries


def _build_review_export(
    *,
    video_id: str,
    session_id: str | None,
    source_filename: str,
    duration_sec: float,
    fps: float,
    has_embedded_sei: bool,
    all_tags: list[str],
    metadata_json: dict[str, object],
    created_at: datetime,
    event_records: list[Event],
    sei_records: list[SeiFrame],
    object_detections: VideoDetectionBatch,
    major_events: list[dict[str, object]],
) -> ReviewExportData:
    timeline_frame_count = int(metadata_json.get("source_video_frame_count", object_detections.frame_count))
    return ReviewExportData(
        exported_at=datetime.now(timezone.utc),
        video=VideoRecord(
            video_id=video_id,
            session_id=session_id,
            source_filename=source_filename,
            storage_path=None,
            duration_sec=duration_sec,
            fps=fps,
            status="completed",
            created_at=created_at,
            has_embedded_sei=has_embedded_sei,
            has_video_asset=True,
            has_thumbnail_asset="first_frame_thumbnail_filename" in metadata_json,
            has_review_export=True,
            all_tags=all_tags,
            metadata=metadata_json,
        ),
        timeline=VideoTimeline(
            video_id=video_id,
            fps=fps,
            frame_count=timeline_frame_count,
            duration_sec=duration_sec,
            events=[
                TimelineEvent(
                    event_id=event.event_id,
                    event_type=event.event_type,
                    start_frame=event.start_frame,
                    end_frame=event.end_frame,
                    start_time_sec=event.start_time_sec,
                    end_time_sec=event.end_time_sec,
                    confidence=event.confidence,
                    severity=event.severity,  # type: ignore[arg-type]
                    summary=event.summary,
                )
                for event in event_records
            ],
        ),
        events=[
            EventRecord(
                event_id=event.event_id,
                video_id=video_id,
                event_type=event.event_type,
                start_frame=event.start_frame,
                end_frame=event.end_frame,
                start_time_sec=event.start_time_sec,
                end_time_sec=event.end_time_sec,
                confidence=event.confidence,
                severity=event.severity,  # type: ignore[arg-type]
                tags=list(event.tags or []),
                summary=event.summary,
                numeric_evidence={k: v for k, v in (event.numeric_evidence or {}).items()},
            )
            for event in event_records
        ],
        sei_frames=[
            SEIFrameSchema(
                frame_seq_no=frame.frame_seq_no,
                timestamp_sec=frame.timestamp_sec,
                vehicle_speed_mps=frame.vehicle_speed_mps,
                steering_wheel_angle=frame.steering_wheel_angle,
                linear_acceleration_mps2_x=frame.linear_acceleration_mps2_x,
                linear_acceleration_mps2_y=frame.linear_acceleration_mps2_y,
                linear_acceleration_mps2_z=frame.linear_acceleration_mps2_z,
                brake_applied=frame.brake_applied,
                accelerator_pedal_position=frame.accelerator_pedal_position,
                blinker_on_left=frame.blinker_on_left,
                blinker_on_right=frame.blinker_on_right,
                gear_state=frame.gear_state,
                heading_deg=frame.heading_deg,
                autopilot_state=frame.autopilot_state,
                latitude_deg=frame.latitude_deg,
                longitude_deg=frame.longitude_deg,
                speed_limit_mps=frame.speed_limit_mps,
            )
            for frame in sei_records
        ],
        object_detections=VideoObjectDetections(
            video_id=video_id,
            source_fps=object_detections.source_fps,
            sampled_fps=object_detections.sampled_fps,
            sample_interval_frames=object_detections.sample_interval_frames,
            input_width=object_detections.input_width,
            input_height=object_detections.input_height,
            confidence_threshold=object_detections.confidence_threshold,
            model_name=object_detections.model_name,
            inference_dtype=object_detections.inference_dtype,  # type: ignore[arg-type]
            frames=[
                ObjectDetectionFrame(
                    frame_seq_no=frame.frame_seq_no,
                    timestamp_sec=frame.timestamp_sec,
                    detections=[
                        ObjectDetectionBox(
                            class_name=detection.class_name,
                            confidence=detection.confidence,
                            x1=detection.x1,
                            y1=detection.y1,
                            x2=detection.x2,
                            y2=detection.y2,
                        )
                        for detection in frame.detections
                    ],
                )
                for frame in object_detections.frames
            ],
        ),
        major_events=[MajorEventSummary.model_validate(event) for event in major_events],
    )


def _write_artifacts(
    video_id: str,
    frames: list[SeiFrame],
    events: list[Event],
    object_detections: VideoDetectionBatch,
    review_export: ReviewExportData,
) -> None:
    sei_csv_path, events_json_path, object_detections_path, review_export_path, _ = _artifact_paths(video_id)

    with sei_csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "frame_seq_no",
                "timestamp_sec",
                "vehicle_speed_mps",
                "steering_wheel_angle",
                "linear_acceleration_mps2_x",
                "linear_acceleration_mps2_y",
                "linear_acceleration_mps2_z",
                "brake_applied",
                "accelerator_pedal_position",
                "blinker_on_left",
                "blinker_on_right",
                "gear_state",
                "heading_deg",
                "autopilot_state",
                "latitude_deg",
                "longitude_deg",
                "speed_limit_mps",
            ],
        )
        writer.writeheader()
        for frame in frames:
            writer.writerow(
                {
                    "frame_seq_no": frame.frame_seq_no,
                    "timestamp_sec": frame.timestamp_sec,
                    "vehicle_speed_mps": frame.vehicle_speed_mps,
                    "steering_wheel_angle": frame.steering_wheel_angle,
                    "linear_acceleration_mps2_x": frame.linear_acceleration_mps2_x,
                    "linear_acceleration_mps2_y": frame.linear_acceleration_mps2_y,
                    "linear_acceleration_mps2_z": frame.linear_acceleration_mps2_z,
                    "brake_applied": frame.brake_applied,
                    "accelerator_pedal_position": frame.accelerator_pedal_position,
                    "blinker_on_left": frame.blinker_on_left,
                    "blinker_on_right": frame.blinker_on_right,
                    "gear_state": frame.gear_state,
                    "heading_deg": frame.heading_deg,
                    "autopilot_state": frame.autopilot_state,
                    "latitude_deg": frame.latitude_deg,
                    "longitude_deg": frame.longitude_deg,
                    "speed_limit_mps": frame.speed_limit_mps,
                }
            )

    events_payload = [
        {
            "event_id": event.event_id,
            "event_type": event.event_type,
            "start_frame": event.start_frame,
            "end_frame": event.end_frame,
            "start_time_sec": event.start_time_sec,
            "end_time_sec": event.end_time_sec,
            "confidence": event.confidence,
            "severity": event.severity,
            "summary": event.summary,
            "tags": event.tags,
            "numeric_evidence": event.numeric_evidence,
        }
        for event in events
    ]
    with events_json_path.open("w", encoding="utf-8") as events_file:
        json.dump(events_payload, events_file, indent=2)

    object_detection_payload = {
        "video_id": video_id,
        "source_fps": object_detections.source_fps,
        "frame_count": object_detections.frame_count,
        "sample_interval_frames": object_detections.sample_interval_frames,
        "sampled_fps": object_detections.sampled_fps,
        "input_width": object_detections.input_width,
        "input_height": object_detections.input_height,
        "confidence_threshold": object_detections.confidence_threshold,
        "model_name": object_detections.model_name,
        "inference_dtype": object_detections.inference_dtype,
        "runtime_sec": object_detections.runtime_sec,
        "frames": [
            {
                "frame_seq_no": frame.frame_seq_no,
                "timestamp_sec": frame.timestamp_sec,
                "detections": [
                    {
                        "class_name": detection.class_name,
                        "confidence": detection.confidence,
                        "x1": detection.x1,
                        "y1": detection.y1,
                        "x2": detection.x2,
                        "y2": detection.y2,
                    }
                    for detection in frame.detections
                ],
            }
            for frame in object_detections.frames
        ],
    }
    with object_detections_path.open("w", encoding="utf-8") as detections_file:
        json.dump(object_detection_payload, detections_file, indent=2)

    with review_export_path.open("w", encoding="utf-8") as review_export_file:
        json.dump(review_export.model_dump(mode="json"), review_export_file, indent=2)


def _clamp_progress_pct(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 100.0:
        return 100.0
    return value


def _update_job_progress(
    job_id: str,
    *,
    status: str | None = None,
    message: str | None = None,
    progress_pct: float | None = None,
    video_status: str | None = None,
) -> None:
    _, session_factory = get_session_factory()
    with session_factory() as session:
        job = session.scalar(select(Job).where(Job.job_id == job_id))
        if job is None:
            return
        session_id = job.session_id
        if status is not None:
            job.status = status
        if message is not None:
            job.message = message[:4000]
        if progress_pct is not None:
            job.progress_pct = round(_clamp_progress_pct(progress_pct), 2)
        if video_status is not None:
            video = session.scalar(select(Video).where(Video.video_id == job.video_id))
            if video is not None:
                video.status = video_status
        session.commit()
    _touch_session(session_id)


def _mark_job_failed(job_id: str, reason: str) -> None:
    _, session_factory = get_session_factory()
    with session_factory() as session:
        job = session.scalar(select(Job).where(Job.job_id == job_id))
        session_id: str | None = None
        if job is not None:
            session_id = job.session_id
            job.status = "failed"
            job.message = reason[:4000]
            job.progress_pct = 100.0
            video = session.scalar(select(Video).where(Video.video_id == job.video_id))
            if video is not None:
                video.status = "failed"
                video.metadata_json = {
                    **(video.metadata_json or {}),
                    "failure_reason": reason[:4000],
                }
        session.commit()
    _touch_session(session_id)


@celery_app.task(name="worker.health")
def health() -> dict[str, str | bool]:
    settings = get_settings()
    return {
        "status": "ok",
        "worker": "fast-scenario-worker",
        "gemini_enabled": settings.ENABLE_GEMINI_ENRICHMENT,
    }


@celery_app.task(bind=True, name="worker.build_event_model_embeddings")
def build_event_model_embeddings(
    self: object,
    video_ids: list[str] | None = None,
    limit: int = 0,
    chronos_device_map: str = "cuda",
    cosmos_device: str = "auto",
    chronos_batch_size: int = 64,
    cosmos_batch_size: int = 4,
    skip_existing: bool = True,
    retry_unavailable: bool = False,
) -> dict[str, object]:
    settings = get_settings()
    root = _repo_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    task_id = str(getattr(getattr(self, "request", None), "id", "") or "")
    artifacts_dir = Path(settings.PROCESSING_ARTIFACTS_DIR)
    started_at = datetime.now(timezone.utc).isoformat()
    _write_event_model_build_status(
        {
            "status": "processing",
            "task_id": task_id,
            "started_at": started_at,
            "processed_videos": 0,
            "current_video_id": None,
            "message": "Building event vector database",
        }
    )

    try:
        from scripts.retrieval import build_event_model_embeddings as builder

        def _on_progress(progress: dict[str, object]) -> None:
            _write_event_model_build_status(
                {
                    "status": "processing",
                    "task_id": task_id,
                    **progress,
                }
            )

        result = builder.build_caches(
            artifacts_dir=artifacts_dir,
            video_ids=video_ids,
            limit=limit,
            chronos_device_map=chronos_device_map,
            cosmos_device=cosmos_device,
            chronos_batch_size=chronos_batch_size,
            cosmos_batch_size=cosmos_batch_size,
            skip_existing=skip_existing,
            retry_unavailable=retry_unavailable,
            progress_callback=_on_progress,
        )
        try:
            from shared_retrieval import build_zvec_event_vector_database

            result["zvec_event_vector_database"] = build_zvec_event_vector_database(artifacts_dir=artifacts_dir)
        except Exception as zvec_exc:  # noqa: BLE001
            result["zvec_event_vector_database"] = {
                "status": "failed",
                "error": str(zvec_exc),
            }
        completed_at = datetime.now(timezone.utc).isoformat()
        failed_videos = int(result.get("failed_videos") or 0)
        final_status = "partial" if failed_videos > 0 else "completed"
        final_message = (
            f"Event vector database build completed with {failed_videos} failed videos"
            if failed_videos > 0
            else "Event vector database build completed"
        )
        _write_event_model_build_status(
            {
                "status": final_status,
                "task_id": task_id,
                "completed_at": completed_at,
                "current_video_id": None,
                "message": final_message,
                **result,
            }
        )
        return {"status": final_status, "task_id": task_id, **result}
    except Exception as exc:  # noqa: BLE001
        completed_at = datetime.now(timezone.utc).isoformat()
        _write_event_model_build_status(
            {
                "status": "failed",
                "task_id": task_id,
                "completed_at": completed_at,
                "message": f"{exc}\n{traceback.format_exc()}",
            }
        )
        return {"status": "failed", "task_id": task_id, "error": str(exc)}


@celery_app.task(name="worker.process_video")
def process_video(job_id: str, video_id: str, storage_path: str, source_filename: str) -> dict[str, object]:
    settings = get_settings()
    init_database()
    _, session_factory = get_session_factory()
    overall_start = time.perf_counter()

    try:
        input_path = _resolve_input_video_path(storage_path)
        if not input_path.exists():
            raise FileNotFoundError(f"Uploaded video not found at {input_path}")
        resolved_storage_path = str(input_path)
        _, _, _, _, thumbnail_path = _artifact_paths(video_id)
        try:
            thumbnail_created = _extract_first_frame_thumbnail(input_path, thumbnail_path)
        except Exception:  # noqa: BLE001
            thumbnail_created = False

        with session_factory() as session:
            video = session.scalar(select(Video).where(Video.video_id == video_id))
            job = session.scalar(select(Job).where(Job.job_id == job_id))
            if video is None or job is None:
                raise ValueError("Referenced video/job record does not exist")

            video.status = "processing"
            job.status = "processing"
            job.progress_pct = 0.0
            job.message = "0-10% Extracting embedded SEI telemetry"
            session.commit()

        extract_start = time.perf_counter()
        check_video_has_sei, extract_sei_from_video, dashcam_pb2 = _load_sei_extractors()
        has_sei = bool(check_video_has_sei(resolved_storage_path, dashcam_pb2_module=dashcam_pb2))
        if not has_sei:
            raise ValueError("Uploaded video does not contain decodable SEI messages")

        raw_rows = extract_sei_from_video(resolved_storage_path, dashcam_pb2_module=dashcam_pb2)
        normalized = synchronize_frames(normalize_sei_rows(raw_rows), source_fps=settings.SEI_SOURCE_FPS)
        extract_sei_sec = time.perf_counter() - extract_start

        _update_job_progress(
            job_id,
            status="processing",
            message="10-70% Running YOLO26 object detection",
            progress_pct=10.0,
        )

        object_detection_start = time.perf_counter()
        object_detection_batch = run_video_object_detection(
            input_path,
            settings=settings,
            fallback_fps=settings.SEI_SOURCE_FPS,
        )
        object_detection_sec = time.perf_counter() - object_detection_start

        osm_stage_message = (
            "70-85% Retrieving OSM speed-limit information"
            if settings.ENABLE_MAP_SPEED_LIMITS
            else "70-85% Skipping OSM speed-limit retrieval (feature disabled)"
        )
        _update_job_progress(
            job_id,
            status="processing",
            message=osm_stage_message,
            progress_pct=70.0,
        )

        osm_start = time.perf_counter()
        last_osm_progress_update = 0.0
        osm_fallback_endpoints = tuple(
            endpoint.strip()
            for endpoint in settings.OSM_OVERPASS_FALLBACK_ENDPOINTS.split(",")
            if endpoint.strip()
        )

        def _on_osm_progress(done_count: int, total_count: int) -> None:
            nonlocal last_osm_progress_update
            if total_count <= 0:
                return
            now = time.perf_counter()
            if done_count < total_count and (now - last_osm_progress_update) < 0.8:
                return
            progress_pct = 70.0 + 15.0 * (done_count / total_count)
            _update_job_progress(
                job_id,
                status="processing",
                message=osm_stage_message,
                progress_pct=progress_pct,
            )
            last_osm_progress_update = now

        enriched_frames = enrich_frames_with_speed_limits(
            normalized,
            enabled=settings.ENABLE_MAP_SPEED_LIMITS,
            query_coord_precision=settings.OSM_SPEED_LIMIT_COORD_PRECISION,
            max_queries=settings.OSM_SPEED_LIMIT_MAX_QUERIES,
            osm_endpoint=settings.OSM_OVERPASS_ENDPOINT,
            osm_fallback_endpoints=osm_fallback_endpoints,
            query_radius_m=settings.OSM_SPEED_LIMIT_QUERY_RADIUS_M,
            request_timeout_sec=settings.OSM_SPEED_LIMIT_REQUEST_TIMEOUT_SEC,
            request_max_retries_per_endpoint=settings.OSM_OVERPASS_MAX_RETRIES_PER_ENDPOINT,
            request_retry_backoff_base_sec=settings.OSM_OVERPASS_RETRY_BACKOFF_BASE_SEC,
            request_retry_backoff_max_sec=settings.OSM_OVERPASS_RETRY_BACKOFF_MAX_SEC,
            progress_callback=_on_osm_progress,
        )
        osm_enrichment_sec = time.perf_counter() - osm_start
        _update_job_progress(
            job_id,
            status="processing",
            message="85-100% Processing data to detect scenarios",
            progress_pct=85.0,
        )

        detect_start = time.perf_counter()
        easy_events = detect_easy_events(
            enriched_frames,
            thresholds=EasyEventThresholds(source_fps=settings.SEI_SOURCE_FPS),
        )
        lane_departure_events = detect_lane_departure_events(
            enriched_frames,
            thresholds=LaneDepartureThresholds(source_fps=settings.SEI_SOURCE_FPS),
        )
        speeding_events = detect_speeding_events(
            enriched_frames,
            thresholds=SpeedingThresholds(source_fps=settings.SEI_SOURCE_FPS),
        )
        object_safety_events = detect_object_safety_events(
            enriched_frames,
            object_detection_batch,
            thresholds=ObjectSafetyThresholds(detection_sample_fps=object_detection_batch.sampled_fps),
        )
        detected_events = sorted(
            [*easy_events, *lane_departure_events, *speeding_events, *object_safety_events],
            key=lambda event: (event.start_frame, event.event_type),
        )

        _update_job_progress(
            job_id,
            status="processing",
            message="85-100% Processing data to detect scenarios",
            progress_pct=94.0,
        )

        sei_records = [
            SeiFrame(
                video_id=video_id,
                frame_seq_no=frame.frame_seq_no,
                timestamp_sec=frame.timestamp_sec,
                vehicle_speed_mps=frame.vehicle_speed_mps,
                steering_wheel_angle=frame.steering_wheel_angle,
                linear_acceleration_mps2_x=frame.linear_acceleration_mps2_x,
                linear_acceleration_mps2_y=frame.linear_acceleration_mps2_y,
                linear_acceleration_mps2_z=frame.linear_acceleration_mps2_z,
                brake_applied=frame.brake_applied,
                accelerator_pedal_position=frame.accelerator_pedal_position,
                blinker_on_left=frame.blinker_on_left,
                blinker_on_right=frame.blinker_on_right,
                gear_state=frame.gear_state,
                heading_deg=frame.heading_deg,
                autopilot_state=frame.autopilot_state,
                latitude_deg=frame.latitude_deg,
                longitude_deg=frame.longitude_deg,
                speed_limit_mps=frame.speed_limit_mps,
                raw_payload=frame.raw_payload,
            )
            for frame in enriched_frames
        ]

        event_records = [
            Event(
                event_id=str(uuid4()),
                video_id=video_id,
                event_type=event.event_type,
                start_frame=event.start_frame,
                end_frame=event.end_frame,
                start_time_sec=event.start_time_sec,
                end_time_sec=event.end_time_sec,
                confidence=event.confidence,
                severity=event.severity,
                tags=event.tags,
                summary=event.summary,
                numeric_evidence=event.numeric_evidence,
            )
            for event in detected_events
        ]
        object_detection_records = [
            ObjectDetection(
                video_id=video_id,
                frame_seq_no=frame.frame_seq_no,
                timestamp_sec=frame.timestamp_sec,
                class_name=detection.class_name,
                confidence=detection.confidence,
                x1=detection.x1,
                y1=detection.y1,
                x2=detection.x2,
                y2=detection.y2,
                input_width=object_detection_batch.input_width,
                input_height=object_detection_batch.input_height,
                model_name=object_detection_batch.model_name,
                inference_dtype=object_detection_batch.inference_dtype,
            )
            for frame in object_detection_batch.frames
            for detection in frame.detections
        ]
        detect_scenarios_sec = time.perf_counter() - detect_start

        persist_start = time.perf_counter()
        review_export: ReviewExportData | None = None
        with session_factory() as session:
            video = session.scalar(select(Video).where(Video.video_id == video_id))
            job = session.scalar(select(Job).where(Job.job_id == job_id))
            if video is None or job is None:
                raise ValueError("Referenced video/job record disappeared during processing")

            session.execute(delete(SeiFrame).where(SeiFrame.video_id == video_id))
            session.execute(delete(Event).where(Event.video_id == video_id))
            session.execute(delete(ObjectDetection).where(ObjectDetection.video_id == video_id))

            session.add_all(sei_records)
            session.add_all(event_records)
            session.add_all(object_detection_records)

            video.source_filename = source_filename
            video.storage_path = resolved_storage_path
            video.status = "completed"
            video.has_embedded_sei = True
            video.fps = object_detection_batch.source_fps
            decoded_duration_sec = (
                object_detection_batch.frame_count / object_detection_batch.source_fps
                if object_detection_batch.source_fps > 0
                else 0.0
            )
            video.duration_sec = max(
                decoded_duration_sec,
                enriched_frames[-1].timestamp_sec if enriched_frames else 0.0,
            )
            video.all_tags = sorted({event.event_type for event in event_records})
            video.processing_version = "m2-yolo26-v2"
            persist_results_sec = time.perf_counter() - persist_start
            total_processing_sec = time.perf_counter() - overall_start
            object_detection_runtime = object_detection_batch.runtime_sec or {}
            processing_step_durations_sec = {
                "extract_embedded_sei": round(extract_sei_sec, 3),
                "sample_object_detection_frames": round(object_detection_runtime.get("sample_frames", 0.0), 3),
                "load_object_detection_model": round(object_detection_runtime.get("load_model", 0.0), 3),
                "run_object_detection": round(
                    object_detection_runtime.get("inference", object_detection_sec),
                    3,
                ),
                "postprocess_object_detections": round(object_detection_runtime.get("postprocess", 0.0), 3),
                "run_object_detection_total": round(object_detection_sec, 3),
                "retrieve_osm_speed_limits": round(osm_enrichment_sec, 3),
                "detect_scenarios": round(detect_scenarios_sec, 3),
                "persist_results": round(persist_results_sec, 3),
                "total_processing": round(total_processing_sec, 3),
            }
            object_detection_count = len(object_detection_records)
            event_type_counts = Counter(event.event_type for event in event_records)
            major_events = _build_major_event_summaries(event_records)
            metadata_json = {
                **(video.metadata_json or {}),
                "sei_frame_count": len(sei_records),
                "easy_event_count": sum(
                    event_type_counts[event_type]
                    for event_type in {"harsh_brake", "harsh_accel", "harsh_turn", "aggressive_driving"}
                ),
                "lane_departure_event_count": event_type_counts["lane_departure"],
                "signaled_lane_departure_event_count": event_type_counts["signaled_lane_departure"],
                "speeding_event_count": event_type_counts["speeding"],
                "severe_speeding_event_count": event_type_counts["severe_speeding"],
                "following_distance_event_count": event_type_counts["following_distance"],
                "tailgating_event_count": event_type_counts["tailgating"],
                "fcw_warning_event_count": event_type_counts["fcw_warning"],
                "collision_warning_event_count": event_type_counts["collision_warning"],
                "near_collision_event_count": event_type_counts["near_collision"],
                "near_pedestrian_collision_event_count": event_type_counts["near_pedestrian_collision"],
                "object_in_lane_event_count": event_type_counts["object_in_lane"],
                "vru_at_risk_event_count": event_type_counts["vru_at_risk"],
                "source_video_fps": round(object_detection_batch.source_fps, 4),
                "source_video_frame_count": object_detection_batch.frame_count,
                "object_detection_model": object_detection_batch.model_name,
                "object_detection_sample_interval_frames": object_detection_batch.sample_interval_frames,
                "object_detection_sampled_fps": round(object_detection_batch.sampled_fps, 4),
                "object_detection_input_width": object_detection_batch.input_width,
                "object_detection_input_height": object_detection_batch.input_height,
                "object_detection_confidence_threshold": object_detection_batch.confidence_threshold,
                "object_detection_inference_dtype": object_detection_batch.inference_dtype,
                "object_detection_frame_count": len(object_detection_batch.frames),
                "object_detection_count": object_detection_count,
                "object_detection_runtime_sec": object_detection_runtime,
                "map_speed_limits_enabled": settings.ENABLE_MAP_SPEED_LIMITS,
                "processing_step_durations_sec": processing_step_durations_sec,
                "major_events": major_events,
                "review_export_filename": "review_export.json",
                "has_video_asset": True,
            }
            if thumbnail_created:
                metadata_json["first_frame_thumbnail_filename"] = "first_frame.jpg"
            video.metadata_json = metadata_json

            job.status = "completed"
            job.progress_pct = 100.0
            job.message = (
                f"Processed {len(sei_records)} SEI frames, {object_detection_count} object detections, "
                f"and {len(event_records)} events (easy + moderate object safety + lane_departure + speeding). "
                f"Timings (s): extract={processing_step_durations_sec['extract_embedded_sei']}, "
                f"sample_frames={processing_step_durations_sec['sample_object_detection_frames']}, "
                f"load_model={processing_step_durations_sec['load_object_detection_model']}, "
                f"osm={processing_step_durations_sec['retrieve_osm_speed_limits']}, "
                f"detect_objects={processing_step_durations_sec['run_object_detection_total']}, "
                f"infer_objects={processing_step_durations_sec['run_object_detection']}, "
                f"detect={processing_step_durations_sec['detect_scenarios']}, "
                f"persist={processing_step_durations_sec['persist_results']}, "
                f"total={processing_step_durations_sec['total_processing']}."
            )

            review_export = _build_review_export(
                video_id=video_id,
                session_id=video.session_id,
                source_filename=source_filename,
                duration_sec=video.duration_sec,
                fps=video.fps,
                has_embedded_sei=video.has_embedded_sei,
                all_tags=list(video.all_tags or []),
                metadata_json=metadata_json,
                created_at=video.created_at,
                event_records=event_records,
                sei_records=sei_records,
                object_detections=object_detection_batch,
                major_events=major_events,
            )

            session.commit()

        if review_export is None:
            raise ValueError("Review export payload was not created")

        _write_artifacts(
            video_id=video_id,
            frames=sei_records,
            events=event_records,
            object_detections=object_detection_batch,
            review_export=review_export,
        )
        with session_factory() as session:
            indexed_video = session.scalar(select(Video).where(Video.video_id == video_id))
            if indexed_video is not None:
                index_review_export(session, video=indexed_video, review_export=review_export)
                session.commit()
        _touch_session(review_export.video.session_id)

        return {
            "status": "completed",
            "job_id": job_id,
            "video_id": video_id,
            "sei_frame_count": len(sei_records),
            "object_detection_count": len(object_detection_records),
            "event_count": len(event_records),
        }

    except Exception as exc:  # noqa: BLE001
        _mark_job_failed(job_id=job_id, reason=f"{exc}\n{traceback.format_exc()}")
        return {"status": "failed", "job_id": job_id, "video_id": video_id, "error": str(exc)}
