from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session
from shared_schemas import EventRecord

from app.db.session import get_db_session
from app.services.serializers import to_event
from shared_db.models import Event

router = APIRouter()


@router.get("/{event_id}", response_model=EventRecord)
def get_event(event_id: UUID, db: Session = Depends(get_db_session)) -> EventRecord:
    event = db.scalar(select(Event).where(Event.event_id == str(event_id)))
    if event is None:
        raise HTTPException(status_code=404, detail="Event not found")
    return to_event(event)


@router.get("/{event_id}/thumbnail")
def get_event_thumbnail(event_id: UUID, db: Session = Depends(get_db_session)) -> dict[str, object]:
    event = db.scalar(select(Event).where(Event.event_id == str(event_id)))
    if event is None:
        raise HTTPException(status_code=404, detail="Event not found")
    return {
        "event_id": str(event_id),
        "thumbnail": None,
        "message": "Thumbnail generation not yet implemented for Milestone 1 bootstrap.",
    }


@router.get("/{event_id}/clip")
def get_event_clip(event_id: UUID, db: Session = Depends(get_db_session)) -> dict[str, object]:
    event = db.scalar(select(Event).where(Event.event_id == str(event_id)))
    if event is None:
        raise HTTPException(status_code=404, detail="Event not found")
    return {
        "event_id": str(event_id),
        "clip": None,
        "message": "Clip export not yet implemented for Milestone 1 bootstrap.",
    }


@router.post("/{event_id}/retrieve-similar")
def retrieve_similar_from_event(event_id: UUID) -> dict[str, object]:
    return {"event_id": str(event_id), "results": []}
