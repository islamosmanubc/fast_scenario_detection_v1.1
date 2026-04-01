from __future__ import annotations

from datetime import datetime, timezone
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session
from shared_schemas import (
    EventRecord,
    SEIFrame,
    UploadVideoResponse,
    VideoObjectDetections,
    VideoRecord,
    VideoTimeline,
)

from app.db.session import get_db_session
from app.services.serializers import to_event, to_sei_frame, to_timeline_event, to_video, to_video_object_detections
from app.services.storage import get_object_storage
from app.workers.client import dispatch_video_processing
from shared_db.models import Event, Job, ObjectDetection, SeiFrame, Video

router = APIRouter()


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
    video = Video(
        video_id=video_id,
        source_filename=file.filename,
        storage_path=str(saved_path),
        status="processing",
        duration_sec=0.0,
        fps=0.0,
        has_embedded_sei=False,
        all_tags=[],
        metadata_json={"upload_status": "stored", "original_filename": file.filename},
        processing_version="m1-v1",
        created_at=now,
        updated_at=now,
    )
    job = Job(
        job_id=job_id,
        video_id=video_id,
        status="queued",
        message="Upload accepted. Waiting for processing worker.",
        progress_pct=0.0,
        created_at=now,
        updated_at=now,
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
        job.status = "failed"
        job.message = f"Failed to dispatch worker task: {exc}"
        job.progress_pct = 100.0
        video.status = "failed"
        db.add(job)
        db.add(video)
        db.commit()
        raise HTTPException(status_code=503, detail="Processing worker unavailable") from exc

    return UploadVideoResponse(
        video_id=video_id,
        job_id=job_id,
        status="queued",
        message="Video uploaded and processing job queued.",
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

    path = get_object_storage().resolve(video.storage_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Video file not found in storage")

    return FileResponse(path=path, media_type="video/mp4", filename=video.source_filename)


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


@router.post("/{video_id}/retrieve-similar")
def retrieve_similar_from_video(video_id: UUID) -> dict[str, object]:
    return {"video_id": str(video_id), "results": []}
