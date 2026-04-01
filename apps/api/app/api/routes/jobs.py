from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session
from shared_schemas import Job

from app.db.session import get_db_session
from app.services.serializers import to_job
from shared_db.models import Job as JobModel

router = APIRouter()


@router.get("/{job_id}", response_model=Job)
def get_job(job_id: UUID, db: Session = Depends(get_db_session)) -> Job:
    job = db.scalar(select(JobModel).where(JobModel.job_id == str(job_id)))
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return to_job(job)
