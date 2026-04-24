from __future__ import annotations

from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.session import get_db_session
from shared_db.models import Video, VideoEmbedding
from shared_retrieval import build_visualization_response, find_similar_videos, index_video_artifact, rebuild_embedding_index
from shared_schemas import EmbeddingIndexBuildResponse, EmbeddingVisualizationResponse, SimilarVideoMatch

router = APIRouter()


def _artifacts_dir() -> Path:
    return Path(get_settings().PROCESSING_ARTIFACTS_DIR)


@router.post("/rebuild-index", response_model=EmbeddingIndexBuildResponse)
def rebuild_index(db: Session = Depends(get_db_session)) -> EmbeddingIndexBuildResponse:
    return rebuild_embedding_index(db, artifacts_dir=_artifacts_dir())


@router.get("/visualization", response_model=EmbeddingVisualizationResponse)
def get_embedding_visualization(db: Session = Depends(get_db_session)) -> EmbeddingVisualizationResponse:
    response = build_visualization_response(db)
    if response.total_videos > 0:
        return response

    completed_video_count = db.scalar(select(func.count(Video.video_id)).where(Video.status == "completed")) or 0
    if completed_video_count <= 0:
        return response

    rebuild_embedding_index(db, artifacts_dir=_artifacts_dir())
    return build_visualization_response(db)


@router.get("/videos/{video_id}/neighbors", response_model=list[SimilarVideoMatch])
def get_similar_videos(
    video_id: UUID,
    limit: int = Query(default=8, ge=1, le=24),
    db: Session = Depends(get_db_session),
) -> list[SimilarVideoMatch]:
    video = db.get(Video, str(video_id))
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found")

    if db.get(VideoEmbedding, str(video_id)) is None:
        index_video_artifact(db, video=video, artifacts_dir=_artifacts_dir())
        db.commit()

    return find_similar_videos(db, video_id=str(video_id), limit=limit)
