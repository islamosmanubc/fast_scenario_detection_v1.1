from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session
from shared_retrieval import find_similar_videos, index_review_export
from shared_schemas import (
    EventRecord,
    ImportReviewResponse,
    QueueLocalFolderRequest,
    ReviewExportData,
    SEIFrame,
    SimilarVideoMatch,
    UploadFolderResponse,
    UploadVideoResponse,
    VideoObjectDetections,
    VideoRecord,
    VideoTimeline,
)

from app.config import get_settings
from app.db.session import get_db_session
from app.services.serializers import to_event, to_sei_frame, to_timeline_event, to_video, to_video_object_detections
from app.services.storage import get_object_storage
from app.workers.client import dispatch_video_processing
from shared_db.models import Event, Job, ObjectDetection, ProcessingSession, SeiFrame, Video

router = APIRouter()


def _artifacts_dir(video_id: str) -> Path:
    settings = get_settings()
    path = Path(settings.PROCESSING_ARTIFACTS_DIR) / video_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def _thumbnail_path(video_id: str) -> Path:
    return _artifacts_dir(video_id) / "first_frame.jpg"


def _review_export_path(video_id: str) -> Path:
    return _artifacts_dir(video_id) / "review_export.json"


def _is_mp4_upload(upload: UploadFile) -> bool:
    filename = upload.filename or ""
    return filename.lower().endswith(".mp4")


def _is_mp4_path(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() == ".mp4"


def _normalize_relative_path(relative_path: str | None) -> str | None:
    if not relative_path:
        return None
    normalized = str(relative_path).replace("\\", "/").strip()
    return normalized or None


def _derive_folder_display_name(relative_paths: list[str], files: list[UploadFile]) -> str:
    for relative_path in relative_paths:
        parts = [part for part in Path(relative_path).parts if part not in {"", "."}]
        if len(parts) >= 2:
            return parts[0]
    if files and files[0].filename:
        return "Uploaded folder"
    return "Video folder"


def _build_base_video_metadata(
    *,
    original_filename: str,
    upload_source_type: str,
    relative_path: str | None = None,
) -> dict[str, object]:
    metadata: dict[str, object] = {
        "upload_status": "stored",
        "original_filename": original_filename,
        "upload_source_type": upload_source_type,
        "has_video_asset": True,
    }
    if relative_path:
        metadata["relative_path"] = relative_path
    return metadata


def _queue_folder_entries(
    *,
    db: Session,
    display_name: str,
    entries: list[dict[str, object]],
    session_metadata: dict[str, object] | None = None,
    skipped_existing_count: int = 0,
) -> UploadFolderResponse:
    if not entries:
        raise HTTPException(status_code=400, detail="Folder upload must include at least one .mp4 file")

    session_id = str(uuid4())
    now = datetime.now(tz=timezone.utc)
    session = ProcessingSession(
        session_id=session_id,
        source_type="video_folder",
        display_name=display_name,
        total_items=len(entries),
        metadata_json=session_metadata or {"upload_source_type": "video_folder"},
        created_at=now,
        updated_at=now,
    )
    db.add(session)

    dispatch_payloads: list[tuple[str, str, str, str]] = []

    for entry in entries:
        video_id = str(uuid4())
        job_id = str(uuid4())
        source_filename = str(entry["source_filename"])
        storage_path = str(entry["storage_path"])
        relative_path = _normalize_relative_path(entry.get("relative_path"))  # type: ignore[arg-type]
        metadata_overrides = dict(entry.get("metadata_overrides", {}))  # type: ignore[arg-type]
        metadata_json = _build_base_video_metadata(
            original_filename=source_filename,
            upload_source_type="video_folder",
            relative_path=relative_path,
        )
        metadata_json.update(metadata_overrides)

        video, job = _create_video_and_job(
            video_id=video_id,
            job_id=job_id,
            source_filename=source_filename,
            storage_path=storage_path,
            now=now,
            session_id=session_id,
            metadata_json=metadata_json,
        )
        db.add(video)
        db.add(job)
        dispatch_payloads.append((job_id, video_id, storage_path, source_filename))

    db.commit()

    dispatch_failures = 0
    for job_id, video_id, storage_path, source_filename in dispatch_payloads:
        try:
            dispatch_video_processing(
                job_id=job_id,
                video_id=video_id,
                storage_path=storage_path,
                source_filename=source_filename,
            )
        except Exception as exc:  # noqa: BLE001
            dispatch_failures += 1
            _mark_dispatch_failure(db, video_id=video_id, job_id=job_id, exc=exc)

    if dispatch_failures == len(dispatch_payloads):
        status = "failed"
        message = "Folder queued, but dispatching worker tasks failed for every video."
    else:
        status = "queued"
        message = f"Folder queued. Queued {len(dispatch_payloads) - dispatch_failures}/{len(dispatch_payloads)} videos."
        if skipped_existing_count > 0:
            message += f" Skipped {skipped_existing_count} already queued or processed local videos."

    return UploadFolderResponse(
        session_id=session_id,
        status=status,  # type: ignore[arg-type]
        total_videos=len(dispatch_payloads),
        message=message,
    )


def _create_video_and_job(
    *,
    video_id: str,
    job_id: str,
    source_filename: str,
    storage_path: str,
    now: datetime,
    session_id: str | None,
    metadata_json: dict[str, object],
) -> tuple[Video, Job]:
    return (
        Video(
            video_id=video_id,
            session_id=session_id,
            source_filename=source_filename,
            storage_path=storage_path,
            status="processing",
            duration_sec=0.0,
            fps=0.0,
            has_embedded_sei=False,
            all_tags=[],
            metadata_json=metadata_json,
            processing_version="m1-v1",
            created_at=now,
            updated_at=now,
        ),
        Job(
            job_id=job_id,
            session_id=session_id,
            video_id=video_id,
            status="queued",
            message="Upload accepted. Waiting for processing worker.",
            progress_pct=0.0,
            created_at=now,
            updated_at=now,
        ),
    )


def _mark_dispatch_failure(db: Session, *, video_id: str, job_id: str, exc: Exception) -> None:
    video = db.scalar(select(Video).where(Video.video_id == video_id))
    job = db.scalar(select(Job).where(Job.job_id == job_id))
    if video is None or job is None:
        return

    job.status = "failed"
    job.message = f"Failed to dispatch worker task: {exc}"
    job.progress_pct = 100.0
    video.status = "failed"
    db.add(job)
    db.add(video)
    db.commit()


def _active_local_source_paths(db: Session) -> set[str]:
    active_statuses = {"queued", "processing", "completed"}
    paths: set[str] = set()
    videos = db.scalars(select(Video).where(Video.status.in_(active_statuses))).all()
    for video in videos:
        metadata = video.metadata_json or {}
        local_source_path = metadata.get("local_source_path")
        if isinstance(local_source_path, str) and local_source_path:
            paths.add(local_source_path)
    return paths


@router.post("/upload", response_model=UploadVideoResponse)
def upload_video(
    file: UploadFile = File(...),
    db: Session = Depends(get_db_session),
) -> UploadVideoResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing upload filename")

    video_id = str(uuid4())
    job_id = str(uuid4())
    storage = get_object_storage()
    saved_path = storage.save_upload(upload=file, video_id=video_id)
    now = datetime.now(tz=timezone.utc)
    video, job = _create_video_and_job(
        video_id=video_id,
        job_id=job_id,
        source_filename=file.filename,
        storage_path=str(saved_path),
        now=now,
        session_id=None,
        metadata_json=_build_base_video_metadata(
            original_filename=file.filename,
            upload_source_type="single_video",
        ),
    )

    db.add(video)
    db.add(job)
    db.commit()

    try:
        dispatch_video_processing(
            job_id=job_id,
            video_id=video_id,
            storage_path=str(saved_path),
            source_filename=file.filename,
        )
    except Exception as exc:  # noqa: BLE001
        _mark_dispatch_failure(db, video_id=video_id, job_id=job_id, exc=exc)
        raise HTTPException(status_code=503, detail="Processing worker unavailable") from exc

    return UploadVideoResponse(
        video_id=video_id,
        job_id=job_id,
        status="queued",
        message="Video uploaded and processing job queued.",
    )


@router.post("/upload-folder", response_model=UploadFolderResponse)
def upload_video_folder(
    files: list[UploadFile] = File(...),
    relative_paths: list[str] = Form([]),
    display_name: str | None = Form(default=None),
    db: Session = Depends(get_db_session),
) -> UploadFolderResponse:
    valid_entries: list[dict[str, object]] = []
    storage = get_object_storage()
    for index, upload in enumerate(files):
        if not upload.filename:
            continue
        if not _is_mp4_upload(upload):
            continue
        video_id = str(uuid4())
        saved_path = storage.save_upload(upload=upload, video_id=video_id)
        relative_path = _normalize_relative_path(relative_paths[index] if index < len(relative_paths) else None)
        valid_entries.append(
            {
                "source_filename": upload.filename or "upload.mp4",
                "storage_path": str(saved_path),
                "relative_path": relative_path,
                "metadata_overrides": {},
            }
        )

    return _queue_folder_entries(
        db=db,
        display_name=display_name or _derive_folder_display_name(relative_paths, files),
        entries=valid_entries,
        session_metadata={"upload_source_type": "video_folder", "ingest_mode": "browser_upload"},
    )


@router.post("/queue-local-folder", response_model=UploadFolderResponse)
def queue_local_video_folder(
    request: QueueLocalFolderRequest,
    db: Session = Depends(get_db_session),
) -> UploadFolderResponse:
    folder_path = Path(request.folder_path).expanduser()
    if not folder_path.is_absolute():
        raise HTTPException(status_code=400, detail="Local folder path must be an absolute path on the API host")
    if not folder_path.exists():
        raise HTTPException(status_code=400, detail=f"Local folder path does not exist: {folder_path}")
    if not folder_path.is_dir():
        raise HTTPException(status_code=400, detail=f"Local folder path is not a directory: {folder_path}")

    iterator = folder_path.rglob("*") if request.recursive else folder_path.glob("*")
    mp4_files = sorted((path for path in iterator if _is_mp4_path(path)), key=lambda path: str(path).lower())
    if not mp4_files:
        raise HTTPException(status_code=400, detail=f"No .mp4 files were found under: {folder_path}")

    entries: list[dict[str, object]] = []
    existing_local_source_paths = _active_local_source_paths(db)
    seen_local_source_paths: set[str] = set()
    skipped_existing_count = 0
    for file_path in mp4_files:
        relative_path = _normalize_relative_path(file_path.relative_to(folder_path).as_posix())
        resolved_file_path = file_path.resolve()
        resolved_file_path_str = str(resolved_file_path)
        if resolved_file_path_str in seen_local_source_paths:
            skipped_existing_count += 1
            continue
        seen_local_source_paths.add(resolved_file_path_str)
        if resolved_file_path_str in existing_local_source_paths:
            skipped_existing_count += 1
            continue
        entries.append(
            {
                "source_filename": file_path.name,
                "storage_path": resolved_file_path_str,
                "relative_path": relative_path,
                "metadata_overrides": {
                    "local_source_path": resolved_file_path_str,
                    "source_folder_path": str(folder_path),
                    "ingest_mode": "local_path",
                },
            }
        )
    if not entries:
        raise HTTPException(
            status_code=409,
            detail=f"No new videos queued; skipped {skipped_existing_count} already queued or processed local videos.",
        )

    return _queue_folder_entries(
        db=db,
        display_name=request.display_name or folder_path.name or str(folder_path),
        entries=entries,
        session_metadata={
            "upload_source_type": "video_folder",
            "ingest_mode": "local_path",
            "source_folder_path": str(folder_path),
            "recursive": request.recursive,
            "skipped_existing_count": skipped_existing_count,
        },
        skipped_existing_count=skipped_existing_count,
    )


@router.post("/import-review-json", response_model=ImportReviewResponse)
def import_review_json(
    file: UploadFile = File(...),
    db: Session = Depends(get_db_session),
) -> ImportReviewResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing upload filename")

    payload_bytes = file.file.read()
    try:
        review_export = ReviewExportData.model_validate_json(payload_bytes)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Invalid review export JSON: {exc}") from exc

    video_id = str(uuid4())
    now = datetime.now(tz=timezone.utc)
    metadata = {k: v for k, v in review_export.video.metadata.items()}
    metadata["upload_source_type"] = "review_json"
    metadata["review_data_origin"] = "imported_json"
    metadata["has_video_asset"] = False
    metadata.pop("first_frame_thumbnail_filename", None)
    metadata["review_export_filename"] = "review_export.json"
    if review_export.major_events:
        metadata["major_events"] = [event.model_dump(mode="json") for event in review_export.major_events]

    all_tags = list(review_export.video.all_tags or [])
    if not all_tags and review_export.events:
        all_tags = sorted({event.event_type for event in review_export.events})

    video = Video(
        video_id=video_id,
        session_id=None,
        source_filename=review_export.video.source_filename,
        storage_path=f"imported://review-json/{video_id}",
        status="completed",
        duration_sec=review_export.video.duration_sec,
        fps=review_export.video.fps,
        has_embedded_sei=review_export.video.has_embedded_sei,
        all_tags=all_tags,
        metadata_json=metadata,
        processing_version=str(metadata.get("processing_version", "review-import-v1")),
        created_at=now,
        updated_at=now,
    )
    db.add(video)

    db.add_all(
        [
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
            for event in review_export.events
        ]
    )
    db.add_all(
        [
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
                raw_payload={},
            )
            for frame in review_export.sei_frames
        ]
    )
    db.add_all(
        [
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
                input_width=review_export.object_detections.input_width,
                input_height=review_export.object_detections.input_height,
                model_name=review_export.object_detections.model_name,
                inference_dtype=review_export.object_detections.inference_dtype,
            )
            for frame in review_export.object_detections.frames
            for detection in frame.detections
        ]
    )
    db.commit()

    _review_export_path(video_id).write_bytes(payload_bytes)
    index_review_export(db, video=video, review_export=review_export)
    db.commit()

    return ImportReviewResponse(
        video_id=video_id,
        status="completed",
        message="Review JSON imported successfully.",
    )


@router.get("/{video_id}", response_model=VideoRecord)
def get_video(video_id: UUID, db: Session = Depends(get_db_session)) -> VideoRecord:
    video = db.scalar(select(Video).where(Video.video_id == str(video_id)))
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found")
    return to_video(video)


@router.get("/{video_id}/asset")
def get_video_asset(video_id: UUID, db: Session = Depends(get_db_session)) -> FileResponse:
    video = db.scalar(select(Video).where(Video.video_id == str(video_id)))
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found")
    metadata = video.metadata_json or {}
    if metadata.get("has_video_asset") is False:
        raise HTTPException(status_code=404, detail="Original video asset is not available for this review")

    path = get_object_storage().resolve(video.storage_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Video file not found in storage")

    return FileResponse(path=path, media_type="video/mp4", filename=video.source_filename)


@router.get("/{video_id}/thumbnail")
def get_video_thumbnail(video_id: UUID, db: Session = Depends(get_db_session)) -> FileResponse:
    video = db.scalar(select(Video).where(Video.video_id == str(video_id)))
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found")

    path = _thumbnail_path(str(video_id))
    if not path.exists():
        raise HTTPException(status_code=404, detail="Thumbnail not found")

    return FileResponse(path=path, media_type="image/jpeg", filename=f"{video.video_id}.jpg")


@router.get("/{video_id}/review-export")
def get_video_review_export(video_id: UUID, db: Session = Depends(get_db_session)) -> FileResponse:
    video = db.scalar(select(Video).where(Video.video_id == str(video_id)))
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found")

    path = _review_export_path(str(video_id))
    if not path.exists():
        raise HTTPException(status_code=404, detail="Review export not found")

    return FileResponse(path=path, media_type="application/json", filename=f"{video.video_id}.json")


@router.get("/{video_id}/events", response_model=list[EventRecord])
def list_video_events(video_id: UUID, db: Session = Depends(get_db_session)) -> list[EventRecord]:
    events = db.scalars(
        select(Event).where(Event.video_id == str(video_id)).order_by(Event.start_frame.asc())
    ).all()
    return [to_event(event) for event in events]


@router.get("/{video_id}/sei-frames", response_model=list[SEIFrame])
def list_video_sei_frames(video_id: UUID, db: Session = Depends(get_db_session)) -> list[SEIFrame]:
    video = db.scalar(select(Video).where(Video.video_id == str(video_id)))
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found")

    frames = db.scalars(
        select(SeiFrame).where(SeiFrame.video_id == str(video_id)).order_by(SeiFrame.frame_seq_no.asc())
    ).all()
    return [to_sei_frame(frame) for frame in frames]


@router.get("/{video_id}/timeline", response_model=VideoTimeline)
def get_video_timeline(video_id: UUID, db: Session = Depends(get_db_session)) -> VideoTimeline:
    video = db.scalar(select(Video).where(Video.video_id == str(video_id)))
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found")

    events = db.scalars(
        select(Event).where(Event.video_id == str(video_id)).order_by(Event.start_frame.asc())
    ).all()
    max_frame = db.scalar(
        select(SeiFrame.frame_seq_no)
        .where(SeiFrame.video_id == str(video_id))
        .order_by(SeiFrame.frame_seq_no.desc())
        .limit(1)
    )
    metadata = video.metadata_json or {}
    source_video_frame_count = metadata.get("source_video_frame_count")
    if isinstance(source_video_frame_count, int) and source_video_frame_count > 0:
        frame_count = source_video_frame_count
    else:
        frame_count = (int(max_frame) + 1) if max_frame is not None else 0

    return VideoTimeline(
        video_id=video.video_id,
        fps=video.fps,
        frame_count=frame_count,
        duration_sec=video.duration_sec,
        events=[to_timeline_event(event) for event in events],
    )


@router.get("/{video_id}/object-detections", response_model=VideoObjectDetections)
def get_video_object_detections(video_id: UUID, db: Session = Depends(get_db_session)) -> VideoObjectDetections:
    video = db.scalar(select(Video).where(Video.video_id == str(video_id)))
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found")

    detections = db.scalars(
        select(ObjectDetection)
        .where(ObjectDetection.video_id == str(video_id))
        .order_by(ObjectDetection.frame_seq_no.asc(), ObjectDetection.id.asc())
    ).all()
    return to_video_object_detections(video, detections)


@router.post("/{video_id}/retrieve-similar", response_model=list[SimilarVideoMatch])
def retrieve_similar_from_video(
    video_id: UUID,
    db: Session = Depends(get_db_session),
) -> list[SimilarVideoMatch]:
    video = db.scalar(select(Video).where(Video.video_id == str(video_id)))
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found")
    return find_similar_videos(db, video_id=str(video_id), limit=8)
