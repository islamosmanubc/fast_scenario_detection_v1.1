from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.session import get_db_session
from app.workers.client import dispatch_event_model_embedding_build
from shared_db.models import Video, VideoEmbedding
from shared_retrieval import (
    EMBEDDING_VERSION,
    build_visualization_response,
    find_similar_event_windows,
    find_similar_videos,
    index_video_artifact,
    rebuild_embedding_index,
)
from shared_schemas import (
    EmbeddingIndexBuildResponse,
    EmbeddingVisualizationResponse,
    EventModelEmbeddingBuildStatus,
    SimilarVideoMatch,
)

router = APIRouter()

_VISUALIZATION_RESPONSE_CACHE_VERSION = "embedding-visualization-response/v5"
_EVENT_MODEL_BUILD_STATUS_FILENAME = ".event_model_embeddings_build_status.json"
_CHRONOS_MODEL_NAME = "amazon/chronos-2"
_CHRONOS_POOLING = "mean_variates_tokens"
_COSMOS_MODEL_NAME = "nvidia/Cosmos-Embed1-448p"
_COSMOS_FRAMES_PER_WINDOW = 8


@dataclass(frozen=True, slots=True)
class _VisualizationCacheKey:
    embedding_version: str
    artifacts_dir: str
    embedding_count: int
    embedding_updated_at: datetime | None
    completed_video_count: int
    video_updated_at: datetime | None
    review_export_count: int
    review_export_mtime_ns: int
    model_cache_count: int
    model_cache_mtime_ns: int


_VISUALIZATION_CACHE_LOCK = Lock()
_VISUALIZATION_CACHE_KEY: _VisualizationCacheKey | None = None
_VISUALIZATION_CACHE_RESPONSE: EmbeddingVisualizationResponse | None = None


class EventModelEmbeddingBuildRequest(BaseModel):
    retry_unavailable: bool = False


def _artifacts_dir() -> Path:
    return Path(get_settings().PROCESSING_ARTIFACTS_DIR)


def _artifact_marker(artifacts_dir: Path, filename: str) -> tuple[int, int]:
    if not artifacts_dir.exists():
        return 0, 0

    count = 0
    latest_mtime_ns = 0
    for path in artifacts_dir.glob(f"*/{filename}"):
        try:
            stat_result = path.stat()
        except OSError:
            continue
        count += 1
        latest_mtime_ns = max(latest_mtime_ns, stat_result.st_mtime_ns)
    return count, latest_mtime_ns


def _visualization_disk_cache_path(artifacts_dir: Path) -> Path:
    return artifacts_dir / ".embedding_visualization_response.json"


def _event_model_build_status_path(artifacts_dir: Path) -> Path:
    return artifacts_dir / _EVENT_MODEL_BUILD_STATUS_FILENAME


def _visualization_cache_key(db: Session, artifacts_dir: Path) -> _VisualizationCacheKey:
    embedding_count, embedding_updated_at = db.execute(
        select(func.count(VideoEmbedding.video_id), func.max(VideoEmbedding.updated_at)).where(
            VideoEmbedding.embedding_version == EMBEDDING_VERSION
        )
    ).one()
    completed_video_count, video_updated_at = db.execute(
        select(func.count(Video.video_id), func.max(Video.updated_at)).where(Video.status == "completed")
    ).one()
    review_export_count, review_export_mtime_ns = _artifact_marker(artifacts_dir, "review_export.json")
    model_cache_count, model_cache_mtime_ns = _artifact_marker(artifacts_dir, "event_model_embeddings.json")
    return _VisualizationCacheKey(
        embedding_version=EMBEDDING_VERSION,
        artifacts_dir=str(artifacts_dir.resolve()),
        embedding_count=int(embedding_count or 0),
        embedding_updated_at=embedding_updated_at,
        completed_video_count=int(completed_video_count or 0),
        video_updated_at=video_updated_at,
        review_export_count=review_export_count,
        review_export_mtime_ns=review_export_mtime_ns,
        model_cache_count=model_cache_count,
        model_cache_mtime_ns=model_cache_mtime_ns,
    )


def _cache_key_payload(cache_key: _VisualizationCacheKey) -> dict[str, object]:
    return {
        "cache_version": _VISUALIZATION_RESPONSE_CACHE_VERSION,
        "embedding_version": cache_key.embedding_version,
        "artifacts_dir": cache_key.artifacts_dir,
        "embedding_count": cache_key.embedding_count,
        "embedding_updated_at": cache_key.embedding_updated_at.isoformat()
        if cache_key.embedding_updated_at is not None
        else None,
        "completed_video_count": cache_key.completed_video_count,
        "video_updated_at": cache_key.video_updated_at.isoformat()
        if cache_key.video_updated_at is not None
        else None,
        "review_export_count": cache_key.review_export_count,
        "review_export_mtime_ns": cache_key.review_export_mtime_ns,
        "model_cache_count": cache_key.model_cache_count,
        "model_cache_mtime_ns": cache_key.model_cache_mtime_ns,
    }


def _read_visualization_disk_cache(
    artifacts_dir: Path,
    cache_key: _VisualizationCacheKey,
) -> EmbeddingVisualizationResponse | None:
    cache_path = _visualization_disk_cache_path(artifacts_dir)
    if not cache_path.exists():
        return None

    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    if not isinstance(payload, dict) or payload.get("cache_key") != _cache_key_payload(cache_key):
        return None

    try:
        return EmbeddingVisualizationResponse.model_validate(payload.get("response"))
    except Exception:  # noqa: BLE001
        return None


def _write_visualization_disk_cache(
    artifacts_dir: Path,
    cache_key: _VisualizationCacheKey,
    response: EmbeddingVisualizationResponse,
) -> None:
    try:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        _visualization_disk_cache_path(artifacts_dir).write_text(
            json.dumps(
                {
                    "cache_key": _cache_key_payload(cache_key),
                    "response": response.model_dump(mode="json"),
                },
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )
    except OSError:
        return


def _event_cache_id(event_payload: dict[str, object]) -> str:
    event_id = event_payload.get("event_id")
    if isinstance(event_id, str) and event_id:
        return event_id
    return f"{event_payload.get('event_type', 'event')}:{event_payload.get('start_time_sec', 0.0)}"


def _has_numeric_vector(raw_vector: object) -> bool:
    return isinstance(raw_vector, list) and bool(raw_vector) and all(isinstance(value, (int, float)) for value in raw_vector)


def _has_unavailable_marker(raw_reason: object) -> bool:
    return raw_reason is True or (isinstance(raw_reason, str) and bool(raw_reason))


def _event_model_cache_summary(artifacts_dir: Path) -> dict[str, int]:
    total_videos = 0
    cached_videos = 0
    total_event_windows = 0
    chronos_event_windows = 0
    cosmos_event_windows = 0
    complete_event_windows = 0
    unavailable_event_windows = 0
    resolved_event_windows = 0

    if not artifacts_dir.exists():
        return {
            "total_videos": 0,
            "cached_videos": 0,
            "missing_videos": 0,
            "total_event_windows": 0,
            "chronos_event_windows": 0,
            "cosmos_event_windows": 0,
            "complete_event_windows": 0,
            "unavailable_event_windows": 0,
            "resolved_event_windows": 0,
        }

    for review_export_path in sorted(artifacts_dir.glob("*/review_export.json")):
        total_videos += 1
        try:
            review_export = json.loads(review_export_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue

        raw_events = review_export.get("events") if isinstance(review_export, dict) else None
        event_ids = [_event_cache_id(event) for event in raw_events if isinstance(event, dict)] if isinstance(raw_events, list) else []
        total_event_windows += len(event_ids)

        cache_path = review_export_path.parent / "event_model_embeddings.json"
        try:
            cache_payload = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue

        raw_cached_events = cache_payload.get("events") if isinstance(cache_payload, dict) else None
        if not isinstance(raw_cached_events, list):
            continue

        chronos_cache_current = (
            cache_payload.get("chronos_model") == _CHRONOS_MODEL_NAME
            and cache_payload.get("chronos_pooling") == _CHRONOS_POOLING
        )
        cosmos_cache_current = (
            cache_payload.get("cosmos_model") == _COSMOS_MODEL_NAME
            and cache_payload.get("cosmos_frames_per_window") == _COSMOS_FRAMES_PER_WINDOW
        )

        cached_by_event_id = {
            event.get("event_id"): event
            for event in raw_cached_events
            if isinstance(event, dict) and isinstance(event.get("event_id"), str)
        }
        video_complete = True
        for event_id in event_ids:
            cached_event = cached_by_event_id.get(event_id)
            if not isinstance(cached_event, dict):
                video_complete = False
                continue
            has_chronos = chronos_cache_current and _has_numeric_vector(cached_event.get("chronos_vector"))
            has_cosmos = cosmos_cache_current and _has_numeric_vector(cached_event.get("cosmos_vector"))
            chronos_unavailable = _has_unavailable_marker(cached_event.get("chronos_unavailable"))
            cosmos_unavailable = _has_unavailable_marker(cached_event.get("cosmos_unavailable"))
            if has_chronos:
                chronos_event_windows += 1
            if has_cosmos:
                cosmos_event_windows += 1
            if (not has_chronos and chronos_unavailable) or (not has_cosmos and cosmos_unavailable):
                unavailable_event_windows += 1
            if has_chronos and has_cosmos:
                complete_event_windows += 1
            if (has_chronos or chronos_unavailable) and (has_cosmos or cosmos_unavailable):
                resolved_event_windows += 1
            else:
                video_complete = False
        if event_ids and video_complete:
            cached_videos += 1

    return {
        "total_videos": total_videos,
        "cached_videos": cached_videos,
        "missing_videos": max(total_videos - cached_videos, 0),
        "total_event_windows": total_event_windows,
        "chronos_event_windows": chronos_event_windows,
        "cosmos_event_windows": cosmos_event_windows,
        "complete_event_windows": complete_event_windows,
        "unavailable_event_windows": unavailable_event_windows,
        "resolved_event_windows": resolved_event_windows,
    }


def _parse_status_datetime(value: object) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _read_event_model_build_status_payload(artifacts_dir: Path) -> dict[str, object]:
    status_path = _event_model_build_status_path(artifacts_dir)
    try:
        payload = json.loads(status_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _write_event_model_build_status_payload(artifacts_dir: Path, payload: dict[str, object]) -> None:
    try:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        _event_model_build_status_path(artifacts_dir).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except OSError:
        return


def _event_model_build_status(artifacts_dir: Path) -> EventModelEmbeddingBuildStatus:
    summary = _event_model_cache_summary(artifacts_dir)
    payload = _read_event_model_build_status_payload(artifacts_dir)
    raw_status = payload.get("status")
    status = raw_status if raw_status in {"queued", "processing", "completed", "partial", "failed"} else "not_started"
    total_events = summary["total_event_windows"]
    complete_events = summary["complete_event_windows"]
    resolved_events = summary["resolved_event_windows"]
    if status not in {"queued", "processing", "failed"}:
        if total_events > 0 and resolved_events >= total_events:
            status = "completed"
        elif resolved_events > 0 or complete_events > 0:
            status = "partial"
        else:
            status = "not_started"
    elif status == "failed" and total_events > 0 and resolved_events >= total_events:
        status = "completed"

    if status == "completed":
        if summary["unavailable_event_windows"] > 0:
            message = (
                "Event vector database is complete for available windows; "
                f"{summary['unavailable_event_windows']} windows are unavailable."
            )
        else:
            message = "Event vector database is complete."
    elif status in {"queued", "processing"}:
        message = str(payload.get("message") or "Building event vector database.")
    elif status == "partial":
        message = "Event vector database is partially built."
    elif status == "failed":
        message = str(payload.get("message") or "Event vector database build failed.")
    else:
        message = "Event vector database has not been built."

    return EventModelEmbeddingBuildStatus(
        status=status,  # type: ignore[arg-type]
        task_id=str(payload["task_id"]) if payload.get("task_id") else None,
        processed_videos=int(payload.get("processed_videos") or 0),
        current_video_id=str(payload["current_video_id"]) if payload.get("current_video_id") else None,
        started_at=_parse_status_datetime(payload.get("started_at")),
        updated_at=_parse_status_datetime(payload.get("updated_at")),
        completed_at=_parse_status_datetime(payload.get("completed_at")),
        message=message[:4000],
        **summary,
    )


def _clear_visualization_cache() -> None:
    global _VISUALIZATION_CACHE_KEY, _VISUALIZATION_CACHE_RESPONSE
    with _VISUALIZATION_CACHE_LOCK:
        _VISUALIZATION_CACHE_KEY = None
        _VISUALIZATION_CACHE_RESPONSE = None


def _cached_visualization_response(db: Session) -> EmbeddingVisualizationResponse:
    global _VISUALIZATION_CACHE_KEY, _VISUALIZATION_CACHE_RESPONSE

    artifacts_dir = _artifacts_dir()
    cache_key = _visualization_cache_key(db, artifacts_dir)
    with _VISUALIZATION_CACHE_LOCK:
        if cache_key == _VISUALIZATION_CACHE_KEY and _VISUALIZATION_CACHE_RESPONSE is not None:
            return _VISUALIZATION_CACHE_RESPONSE

    disk_response = _read_visualization_disk_cache(artifacts_dir, cache_key)
    if disk_response is not None:
        with _VISUALIZATION_CACHE_LOCK:
            _VISUALIZATION_CACHE_KEY = cache_key
            _VISUALIZATION_CACHE_RESPONSE = disk_response
        return disk_response

    response = build_visualization_response(db, artifacts_dir=artifacts_dir)
    _write_visualization_disk_cache(artifacts_dir, cache_key, response)
    with _VISUALIZATION_CACHE_LOCK:
        _VISUALIZATION_CACHE_KEY = cache_key
        _VISUALIZATION_CACHE_RESPONSE = response
    return response


@router.post("/rebuild-index", response_model=EmbeddingIndexBuildResponse)
def rebuild_index(db: Session = Depends(get_db_session)) -> EmbeddingIndexBuildResponse:
    response = rebuild_embedding_index(db, artifacts_dir=_artifacts_dir())
    _clear_visualization_cache()
    return response


@router.get("/event-model-embeddings/status", response_model=EventModelEmbeddingBuildStatus)
def get_event_model_embedding_status() -> EventModelEmbeddingBuildStatus:
    return _event_model_build_status(_artifacts_dir())


@router.post("/event-model-embeddings/build", response_model=EventModelEmbeddingBuildStatus)
def build_event_model_embedding_cache(
    request: EventModelEmbeddingBuildRequest | None = None,
) -> EventModelEmbeddingBuildStatus:
    artifacts_dir = _artifacts_dir()
    current_status = _event_model_build_status(artifacts_dir)
    retry_unavailable = bool(request and request.retry_unavailable)
    if current_status.status in {"queued", "processing"}:
        return current_status
    if (
        current_status.total_event_windows > 0
        and current_status.resolved_event_windows >= current_status.total_event_windows
        and not (retry_unavailable and current_status.unavailable_event_windows > 0)
    ):
        return current_status

    try:
        task_id = dispatch_event_model_embedding_build(retry_unavailable=retry_unavailable)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"Embedding worker unavailable: {exc}") from exc

    now = datetime.now(timezone.utc).isoformat()
    payload: dict[str, object] = {
        "status": "queued",
        "task_id": task_id,
        "processed_videos": 0,
        "current_video_id": None,
        "started_at": now,
        "updated_at": now,
        "message": "Queued unavailable window retry." if retry_unavailable else "Queued event vector database build.",
        "retry_unavailable": retry_unavailable,
    }
    _write_event_model_build_status_payload(artifacts_dir, payload)
    return _event_model_build_status(artifacts_dir)


@router.get("/visualization", response_model=EmbeddingVisualizationResponse)
def get_embedding_visualization(db: Session = Depends(get_db_session)) -> EmbeddingVisualizationResponse:
    response = _cached_visualization_response(db)
    if response.total_videos > 0:
        return response

    completed_video_count = db.scalar(select(func.count(Video.video_id)).where(Video.status == "completed")) or 0
    if completed_video_count <= 0:
        return response

    rebuild_embedding_index(db, artifacts_dir=_artifacts_dir())
    _clear_visualization_cache()
    return _cached_visualization_response(db)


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


@router.get("/event-neighbors", response_model=list[SimilarVideoMatch])
def get_similar_event_windows(
    video_id: UUID,
    event_id: str = Query(min_length=1),
    point_type: str = Query(pattern="^(event|time_series|multi_vector)$"),
    limit: int = Query(default=8, ge=1, le=24),
    db: Session = Depends(get_db_session),
) -> list[SimilarVideoMatch]:
    video = db.get(Video, str(video_id))
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found")
    return find_similar_event_windows(
        db,
        video_id=str(video_id),
        event_id=event_id,
        point_type=point_type,
        artifacts_dir=_artifacts_dir(),
        limit=limit,
    )
