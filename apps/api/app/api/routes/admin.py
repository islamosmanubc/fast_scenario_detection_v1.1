from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.session import get_db_session
from app.services.storage import get_object_storage
from app.workers.client import dispatch_video_processing
from shared_db.models import Event, Job, SeiFrame, Video

router = APIRouter()


@router.get("/metrics")
def metrics(db: Session = Depends(get_db_session)) -> dict[str, object]:
    return {
        "status": "ok",
        "metrics": {
            "videos": db.scalar(select(func.count(Video.video_id))) or 0,
            "jobs": db.scalar(select(func.count(Job.job_id))) or 0,
            "events": db.scalar(select(func.count(Event.event_id))) or 0,
            "sei_frames": db.scalar(select(func.count(SeiFrame.id))) or 0,
        },
    }


@router.post("/reprocess/{video_id}")
def reprocess_video(video_id: UUID, db: Session = Depends(get_db_session)) -> dict[str, str]:
    video = db.scalar(select(Video).where(Video.video_id == str(video_id)))
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found")
    storage_path = str(get_object_storage().resolve(video.storage_path))

    job = Job(
        job_id=str(uuid4()),
        video_id=video.video_id,
        status="queued",
        message="Reprocess requested",
        progress_pct=0.0,
    )
    db.add(job)
    db.commit()

    dispatch_video_processing(
        job_id=job.job_id,
        video_id=video.video_id,
        storage_path=storage_path,
        source_filename=video.source_filename,
    )
    return {"video_id": str(video_id), "job_id": job.job_id, "status": "queued"}
