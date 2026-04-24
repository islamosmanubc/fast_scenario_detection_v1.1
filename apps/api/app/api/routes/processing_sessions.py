from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session
from shared_schemas import ProcessingSessionRecord

from app.db.session import get_db_session
from app.services.serializers import to_processing_session, to_processing_session_video_item
from shared_db.models import Job, ProcessingSession, Video

router = APIRouter()


@router.get("/{session_id}", response_model=ProcessingSessionRecord)
def get_processing_session(session_id: UUID, db: Session = Depends(get_db_session)) -> ProcessingSessionRecord:
    session_record = db.scalar(select(ProcessingSession).where(ProcessingSession.session_id == str(session_id)))
    if session_record is None:
        raise HTTPException(status_code=404, detail="Processing session not found")

    videos = db.scalars(
        select(Video).where(Video.session_id == str(session_id)).order_by(Video.created_at.asc(), Video.source_filename.asc())
    ).all()
    jobs = db.scalars(
        select(Job).where(Job.session_id == str(session_id)).order_by(Job.created_at.asc(), Job.job_id.asc())
    ).all()
    jobs_by_video_id = {job.video_id: job for job in jobs}

    items = [to_processing_session_video_item(video, jobs_by_video_id.get(video.video_id)) for video in videos]

    queued_videos = sum(1 for item in items if item.status == "queued")
    processing_videos = sum(1 for item in items if item.status == "processing")
    completed_videos = sum(1 for item in items if item.status == "completed")
    failed_videos = sum(1 for item in items if item.status == "failed")
    total_videos = max(session_record.total_items, len(items))
    progress_pct = 0.0
    if total_videos > 0:
        progress_pct = round(sum(item.progress_pct or 0.0 for item in items) / total_videos, 2)

    if total_videos == 0:
        status = "failed"
    elif completed_videos == total_videos:
        status = "completed"
    elif failed_videos == total_videos:
        status = "failed"
    elif (completed_videos + failed_videos) == total_videos and failed_videos > 0:
        status = "partial"
    elif processing_videos > 0 or completed_videos > 0 or failed_videos > 0:
        status = "processing"
    else:
        status = "queued"

    active_items = [item for item in items if item.status == "processing"]
    if status == "completed":
        message = f"Processed {completed_videos}/{total_videos} videos."
    elif status == "partial":
        message = (
            f"Finished folder processing with {completed_videos} completed and {failed_videos} failed "
            f"out of {total_videos} videos."
        )
    elif status == "failed":
        message = f"Folder processing failed for all {total_videos} videos."
    elif active_items:
        lead_item = active_items[0]
        message = (
            f"Processed {completed_videos + failed_videos}/{total_videos} videos. "
            f"Currently processing {processing_videos} video(s). "
            f"{lead_item.source_filename}: {lead_item.message or 'Running pipeline...'}"
        )
    else:
        message = f"Queued {queued_videos}/{total_videos} videos for processing."

    return to_processing_session(
        session_record,
        status=status,
        progress_pct=progress_pct,
        queued_videos=queued_videos,
        processing_videos=processing_videos,
        completed_videos=completed_videos,
        failed_videos=failed_videos,
        message=message,
        items=items,
    )
