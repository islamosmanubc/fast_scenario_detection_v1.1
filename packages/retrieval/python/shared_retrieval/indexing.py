from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sqlalchemy import select
from sqlalchemy.orm import Session

from shared_db.models import Video, VideoEmbedding
from shared_schemas import (
    EmbeddingIndexBuildResponse,
    EmbeddingVisualizationLabel,
    EmbeddingVisualizationPoint,
    EmbeddingVisualizationResponse,
    MajorEventSummary,
    ReviewExportData,
    SimilarVideoMatch,
)

EMBEDDING_VERSION = "event-mixture-svd-tsne-v3"

_EVENT_TYPES: tuple[str, ...] = (
    "harsh_brake",
    "harsh_accel",
    "harsh_turn",
    "aggressive_driving",
    "lane_departure",
    "signaled_lane_departure",
    "speeding",
    "severe_speeding",
    "following_distance",
    "tailgating",
    "fcw_warning",
    "collision_warning",
    "near_collision",
    "near_pedestrian_collision",
    "object_in_lane",
    "vru_at_risk",
)
_OBJECT_GROUPS: tuple[str, ...] = ("car", "truck", "bus", "motorcycle", "pedestrian", "bicycle", "other")
_EVENT_INTERACTIONS: tuple[tuple[str, str], ...] = (
    ("speeding", "lane_departure"),
    ("speeding", "signaled_lane_departure"),
    ("following_distance", "tailgating"),
    ("collision_warning", "near_collision"),
    ("fcw_warning", "collision_warning"),
    ("harsh_turn", "harsh_brake"),
    ("harsh_turn", "aggressive_driving"),
    ("harsh_brake", "aggressive_driving"),
    ("following_distance", "speeding"),
)
_SEVERITY_WEIGHTS: dict[str, float] = {"low": 0.25, "medium": 0.5, "high": 0.75, "critical": 1.0}


@dataclass(slots=True)
class _RawEmbedding:
    event_scores: dict[str, float]
    event_presence: dict[str, float]
    event_first_position: dict[str, float]
    event_mean_severity: dict[str, float]
    event_mean_confidence: dict[str, float]
    object_scores: dict[str, float]
    object_presence: dict[str, float]
    continuous_features: list[float]
    dominant_event_types: list[str]
    feature_summary: dict[str, float | int | list[str]]


@dataclass(slots=True)
class _FinalizedEmbedding:
    vector: list[float]
    normalized_vector: list[float]
    dominant_event_types: list[str]
    event_type_scores: dict[str, float]
    feature_summary: dict[str, float | int | list[str]]


def _safe_ratio(numerator: float, denominator: float) -> float:
    if denominator <= 0:
        return 0.0
    return numerator / denominator


def _clamp(value: float, lower: float, upper: float) -> float:
    if value < lower:
        return lower
    if value > upper:
        return upper
    return value


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float32), q))


def _l2_normalize(vector: np.ndarray) -> np.ndarray:
    magnitude = float(np.linalg.norm(vector))
    if magnitude <= 1e-8:
        return vector.astype(np.float32, copy=True)
    return (vector / magnitude).astype(np.float32, copy=False)


def _major_events_from_metadata(metadata: dict[str, object]) -> list[MajorEventSummary]:
    raw_events = metadata.get("major_events")
    if not isinstance(raw_events, list):
        return []

    major_events: list[MajorEventSummary] = []
    for raw_event in raw_events:
        if not isinstance(raw_event, dict):
            continue
        try:
            major_events.append(MajorEventSummary.model_validate(raw_event))
        except Exception:  # noqa: BLE001
            continue
    return major_events


def _display_event_label(event_type: str) -> str:
    return event_type.replace("_", " ").title()


def _categorize_object_class(class_name: str) -> str:
    normalized = class_name.strip().lower()
    if normalized in {"car", "truck", "bus", "motorcycle", "pedestrian", "bicycle"}:
        return normalized
    if normalized == "person":
        return "pedestrian"
    return "other"


def _extract_raw_embedding(review_export: ReviewExportData) -> _RawEmbedding:
    video_duration_sec = max(float(review_export.video.duration_sec), 1.0)
    video_duration_min = max(video_duration_sec / 60.0, 1.0 / 60.0)

    count_by_type = Counter[str]()
    duration_by_type = Counter[str]()
    severity_sum_by_type = Counter[str]()
    confidence_sum_by_type = Counter[str]()
    earliest_start_fraction_by_type: dict[str, float] = {}

    for event in review_export.events:
        duration = max(0.0, float(event.end_time_sec) - float(event.start_time_sec))
        count_by_type[event.event_type] += 1
        duration_by_type[event.event_type] += duration
        severity_sum_by_type[event.event_type] += _SEVERITY_WEIGHTS.get(event.severity, 0.0)
        confidence_sum_by_type[event.event_type] += max(0.0, min(1.0, float(event.confidence)))
        start_fraction = _clamp(float(event.start_time_sec) / video_duration_sec, 0.0, 1.0)
        previous = earliest_start_fraction_by_type.get(event.event_type)
        if previous is None or start_fraction < previous:
            earliest_start_fraction_by_type[event.event_type] = start_fraction

    event_scores: dict[str, float] = {}
    event_presence: dict[str, float] = {}
    event_first_position: dict[str, float] = {}
    event_mean_severity: dict[str, float] = {}
    event_mean_confidence: dict[str, float] = {}

    for event_type in _EVENT_TYPES:
        count = float(count_by_type[event_type])
        duration = float(duration_by_type[event_type])
        presence = 1.0 if count > 0.0 else 0.0
        count_density = _clamp(count / video_duration_min, 0.0, 8.0) / 8.0
        duration_fraction = _clamp(duration / video_duration_sec, 0.0, 1.0)
        mean_severity = _safe_ratio(float(severity_sum_by_type[event_type]), count)
        mean_confidence = _safe_ratio(float(confidence_sum_by_type[event_type]), count)
        first_position = earliest_start_fraction_by_type.get(event_type, 1.0)
        temporal_prominence = presence * (1.0 - first_position)
        event_score = _clamp(
            (0.36 * count_density)
            + (0.24 * duration_fraction)
            + (0.15 * mean_severity)
            + (0.12 * mean_confidence)
            + (0.13 * temporal_prominence),
            0.0,
            2.0,
        )
        event_scores[event_type] = round(event_score, 6)
        event_presence[event_type] = presence
        event_first_position[event_type] = first_position if presence > 0.0 else 0.0
        event_mean_severity[event_type] = round(mean_severity, 6)
        event_mean_confidence[event_type] = round(mean_confidence, 6)

    sei_frames = review_export.sei_frames
    speeds = [float(frame.vehicle_speed_mps) for frame in sei_frames]
    speed_limits = [float(frame.speed_limit_mps) for frame in sei_frames if frame.speed_limit_mps is not None]
    steering_abs = [abs(float(frame.steering_wheel_angle)) for frame in sei_frames]
    accel_x_abs = [abs(float(frame.linear_acceleration_mps2_x)) for frame in sei_frames]
    accel_y_abs = [abs(float(frame.linear_acceleration_mps2_y)) for frame in sei_frames]
    brake_ratio = _safe_ratio(sum(1.0 for frame in sei_frames if frame.brake_applied), float(len(sei_frames)))
    speeding_fraction = _safe_ratio(
        sum(
            1.0
            for frame in sei_frames
            if frame.speed_limit_mps is not None and frame.vehicle_speed_mps > frame.speed_limit_mps
        ),
        float(len(sei_frames)),
    )
    severe_speeding_fraction = _safe_ratio(
        sum(
            1.0
            for frame in sei_frames
            if frame.speed_limit_mps is not None and frame.vehicle_speed_mps > (frame.speed_limit_mps + 5.0)
        ),
        float(len(sei_frames)),
    )
    autopilot_fraction = _safe_ratio(
        sum(1.0 for frame in sei_frames if frame.autopilot_state.strip().upper() not in {"", "NONE"}),
        float(len(sei_frames)),
    )

    detection_frames = review_export.object_detections.frames
    detection_count_by_group = Counter[str]()
    total_detection_count = 0
    near_detection_ratio_sum = 0.0
    for frame in detection_frames:
        for detection in frame.detections:
            total_detection_count += 1
            group = _categorize_object_class(detection.class_name)
            detection_count_by_group[group] += 1
            if review_export.object_detections.input_height > 0:
                near_detection_ratio_sum += float(detection.y2) / float(review_export.object_detections.input_height)

    sampled_frame_count = max(len(detection_frames), 1)
    object_scores: dict[str, float] = {}
    object_presence: dict[str, float] = {}
    for object_group in _OBJECT_GROUPS:
        density = _safe_ratio(float(detection_count_by_group[object_group]), float(sampled_frame_count))
        normalized_density = _clamp(density / 10.0, 0.0, 1.5)
        object_scores[object_group] = round(normalized_density, 6)
        object_presence[object_group] = 1.0 if density > 0.0 else 0.0

    major_difficulty_values = [float(event.difficulty_rank) for event in review_export.major_events]
    active_event_types = sum(1 for event_type in _EVENT_TYPES if event_presence[event_type] > 0.0)

    continuous_features = [
        _clamp(_mean(speeds) / 30.0, 0.0, 1.6),
        _clamp(_percentile(speeds, 75.0) / 32.0, 0.0, 1.6),
        _clamp((max(speeds) if speeds else 0.0) / 40.0, 0.0, 1.6),
        _clamp(_mean(speed_limits) / 30.0, 0.0, 1.6),
        _clamp(speeding_fraction, 0.0, 1.0),
        _clamp(severe_speeding_fraction, 0.0, 1.0),
        _clamp(_mean(steering_abs) / 70.0, 0.0, 1.6),
        _clamp(_percentile(steering_abs, 75.0) / 90.0, 0.0, 1.6),
        _clamp((max(steering_abs) if steering_abs else 0.0) / 160.0, 0.0, 1.2),
        _clamp(_mean(accel_x_abs) / 5.0, 0.0, 1.6),
        _clamp(_percentile(accel_x_abs, 75.0) / 6.0, 0.0, 1.6),
        _clamp(_mean(accel_y_abs) / 5.0, 0.0, 1.6),
        _clamp(_percentile(accel_y_abs, 75.0) / 6.0, 0.0, 1.6),
        _clamp(brake_ratio, 0.0, 1.0),
        _clamp(_mean([float(frame.accelerator_pedal_position) for frame in sei_frames]), 0.0, 1.0),
        _clamp(autopilot_fraction, 0.0, 1.0),
        _clamp(_safe_ratio(float(total_detection_count), float(sampled_frame_count)) / 12.0, 0.0, 1.5),
        _clamp(_safe_ratio(near_detection_ratio_sum, float(total_detection_count)), 0.0, 1.0),
        _clamp((_mean(major_difficulty_values) if major_difficulty_values else 0.0) / 5.0, 0.0, 1.0),
        _clamp((max(major_difficulty_values) if major_difficulty_values else 0.0) / 5.0, 0.0, 1.0),
        _clamp(active_event_types / max(len(_EVENT_TYPES), 1), 0.0, 1.0),
    ]

    dominant_event_types = [
        event_type
        for event_type, score in sorted(event_scores.items(), key=lambda item: (-item[1], item[0]))
        if score >= 0.05
    ][:3]
    if not dominant_event_types:
        dominant_event_types = list(review_export.video.all_tags[:3]) or ["baseline_driving"]

    feature_summary: dict[str, float | int | list[str]] = {
        "active_event_types": active_event_types,
        "mean_speed_mps": round(_mean(speeds), 4),
        "p75_speed_mps": round(_percentile(speeds, 75.0), 4),
        "max_speed_mps": round(max(speeds) if speeds else 0.0, 4),
        "speeding_fraction": round(speeding_fraction, 4),
        "mean_speed_limit_mps": round(_mean(speed_limits), 4),
        "mean_abs_steering_deg": round(_mean(steering_abs), 4),
        "sampled_object_frame_count": sampled_frame_count,
        "object_detection_count": total_detection_count,
        "dominant_event_types": dominant_event_types,
    }

    return _RawEmbedding(
        event_scores=event_scores,
        event_presence=event_presence,
        event_first_position=event_first_position,
        event_mean_severity=event_mean_severity,
        event_mean_confidence=event_mean_confidence,
        object_scores=object_scores,
        object_presence=object_presence,
        continuous_features=continuous_features,
        dominant_event_types=dominant_event_types,
        feature_summary=feature_summary,
    )


def _compute_idf(
    documents: list[dict[str, float]],
    keys: tuple[str, ...],
    *,
    power: float,
) -> dict[str, float]:
    document_count = max(len(documents), 1)
    idf_scores: dict[str, float] = {}
    for key in keys:
        document_frequency = sum(1 for document in documents if document.get(key, 0.0) > 1e-6)
        base_idf = math.log((1.0 + document_count) / (1.0 + document_frequency)) + 1.0
        idf_scores[key] = round(base_idf**power, 6)
    return idf_scores


def _finalize_embeddings(raw_embeddings: list[_RawEmbedding]) -> list[_FinalizedEmbedding]:
    if not raw_embeddings:
        return []

    event_idf = _compute_idf([raw.event_presence for raw in raw_embeddings], _EVENT_TYPES, power=1.35)
    object_idf = _compute_idf([raw.object_presence for raw in raw_embeddings], _OBJECT_GROUPS, power=1.1)

    finalized: list[_FinalizedEmbedding] = []
    for raw in raw_embeddings:
        feature_values: list[float] = []
        weighted_event_scores: dict[str, float] = {}

        for event_type in _EVENT_TYPES:
            idf = event_idf[event_type]
            weighted_score = raw.event_scores[event_type] * idf
            weighted_event_scores[event_type] = round(weighted_score, 6)
            feature_values.extend(
                [
                    weighted_score,
                    raw.event_presence[event_type] * idf,
                    raw.event_first_position[event_type] * raw.event_presence[event_type] * idf,
                    raw.event_mean_severity[event_type] * idf,
                    raw.event_mean_confidence[event_type] * idf,
                ]
            )

        for left_event, right_event in _EVENT_INTERACTIONS:
            feature_values.append(
                raw.event_scores[left_event]
                * raw.event_scores[right_event]
                * math.sqrt(event_idf[left_event] * event_idf[right_event])
            )

        for object_group in _OBJECT_GROUPS:
            idf = object_idf[object_group]
            feature_values.extend(
                [
                    raw.object_scores[object_group] * idf,
                    raw.object_presence[object_group] * idf,
                ]
            )

        feature_values.extend(raw.continuous_features)
        vector_array = np.asarray(feature_values, dtype=np.float32)
        normalized_vector = _l2_normalize(vector_array)

        dominant_event_types = [
            event_type
            for event_type, score in sorted(weighted_event_scores.items(), key=lambda item: (-item[1], item[0]))
            if score >= 0.08
        ][:3]
        if not dominant_event_types:
            dominant_event_types = list(raw.dominant_event_types or ["baseline_driving"])[:3]

        finalized.append(
            _FinalizedEmbedding(
                vector=vector_array.astype(float).tolist(),
                normalized_vector=normalized_vector.astype(float).tolist(),
                dominant_event_types=dominant_event_types,
                event_type_scores=weighted_event_scores,
                feature_summary=raw.feature_summary,
            )
        )

    return finalized


def _standardize_matrix(matrix: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return matrix
    mean = matrix.mean(axis=0, keepdims=True)
    std = matrix.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    return (matrix - mean) / std


def _reduce_matrix_for_visualization(matrix: np.ndarray) -> np.ndarray:
    sample_count, feature_count = matrix.shape
    if sample_count <= 3 or feature_count <= 2:
        return matrix

    component_count = min(24, sample_count - 1, feature_count - 1)
    if component_count < 2:
        return matrix

    try:
        reduced = TruncatedSVD(n_components=component_count, random_state=42).fit_transform(matrix)
    except Exception:  # noqa: BLE001
        return matrix

    return _standardize_matrix(reduced.astype(np.float32, copy=False))


def _fallback_projection(matrix: np.ndarray) -> list[tuple[float, float]]:
    if matrix.shape[0] == 0:
        return []
    if matrix.shape[0] == 1:
        return [(0.0, 0.0)]
    if matrix.shape[0] == 2:
        return [(-1.0, 0.0), (1.0, 0.0)]

    _, _, vt = np.linalg.svd(matrix, full_matrices=False)
    component_count = min(2, vt.shape[0])
    coordinates = matrix @ vt[:component_count].T
    if component_count == 1:
        coordinates = np.column_stack([coordinates[:, 0], np.zeros((coordinates.shape[0],), dtype=np.float32)])
    return [(float(row[0]), float(row[1])) for row in coordinates]


def _compute_projection(matrix: np.ndarray) -> list[tuple[float, float]]:
    sample_count = matrix.shape[0]
    if sample_count <= 3:
        return _fallback_projection(matrix)

    perplexity = float(min(32, max(6, (sample_count - 1) // 6)))
    try:
        coordinates = TSNE(
            n_components=2,
            perplexity=perplexity,
            metric="cosine",
            init="pca",
            learning_rate="auto",
            random_state=42,
            max_iter=1500,
        ).fit_transform(matrix)
    except Exception:  # noqa: BLE001
        return _fallback_projection(matrix)

    centered = coordinates - coordinates.mean(axis=0, keepdims=True)
    std = centered.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    normalized = centered / std
    return [(float(row[0]), float(row[1])) for row in normalized]


def _choose_cluster_count(matrix: np.ndarray, dominant_event_types: list[list[str]]) -> int:
    sample_count = matrix.shape[0]
    if sample_count <= 1:
        return 1
    if sample_count <= 3:
        return sample_count

    unique_primary_events = len({events[0] for events in dominant_event_types if events})
    max_clusters = min(12, max(3, unique_primary_events + 2), sample_count - 1)
    min_clusters = 2
    if max_clusters <= min_clusters:
        return min_clusters

    best_cluster_count = min_clusters
    best_score = float("-inf")
    for cluster_count in range(min_clusters, max_clusters + 1):
        cluster_labels = KMeans(n_clusters=cluster_count, random_state=42, n_init=20).fit_predict(matrix)
        if len(set(cluster_labels)) < 2:
            continue
        score = silhouette_score(matrix, cluster_labels, metric="cosine")
        if score > best_score:
            best_score = float(score)
            best_cluster_count = cluster_count

    return best_cluster_count


def _cluster_label(top_event_types: list[str]) -> str:
    if not top_event_types:
        return "Baseline Driving Cluster"
    if len(top_event_types) == 1:
        return f"{_display_event_label(top_event_types[0])} Cluster"
    return f"{_display_event_label(top_event_types[0])} + {_display_event_label(top_event_types[1])} Cluster"


def _assign_clusters(
    matrix: np.ndarray,
    embeddings: list[VideoEmbedding],
) -> dict[int, dict[str, object]]:
    if not embeddings:
        return {}

    cluster_count = _choose_cluster_count(
        matrix,
        [list((embedding.metadata_json or {}).get("dominant_event_types", [])) for embedding in embeddings],
    )
    if cluster_count <= 1:
        cluster_labels = np.zeros((len(embeddings),), dtype=int)
    else:
        cluster_labels = KMeans(n_clusters=cluster_count, random_state=42, n_init=32).fit_predict(matrix)

    cluster_event_scores: dict[int, Counter[str]] = defaultdict(Counter)
    for embedding, cluster_id in zip(embeddings, cluster_labels, strict=False):
        event_type_scores = (embedding.metadata_json or {}).get("event_type_scores", {})
        if not isinstance(event_type_scores, dict):
            continue
        for event_type, raw_score in event_type_scores.items():
            if event_type not in _EVENT_TYPES or not isinstance(raw_score, (int, float)):
                continue
            cluster_event_scores[int(cluster_id)][event_type] += float(raw_score)

    used_labels = Counter[str]()
    cluster_info: dict[int, dict[str, object]] = {}
    for cluster_id in sorted(set(int(label) for label in cluster_labels)):
        ranked_events = [
            event_type
            for event_type, score in cluster_event_scores[cluster_id].most_common(3)
            if score > 0.05
        ]
        base_events = ranked_events[:2]
        base_label = _cluster_label(base_events)
        used_labels[base_label] += 1
        label = base_label if used_labels[base_label] == 1 else f"{base_label} {used_labels[base_label]}"
        cluster_info[cluster_id] = {
            "label": label,
            "dominant_event_types": ranked_events[:3],
        }

    for embedding, cluster_id in zip(embeddings, cluster_labels, strict=False):
        metadata = dict(embedding.metadata_json or {})
        metadata["cluster_id"] = int(cluster_id)
        metadata["cluster_label"] = str(cluster_info[int(cluster_id)]["label"])
        metadata["cluster_event_types"] = list(cluster_info[int(cluster_id)]["dominant_event_types"])
        embedding.metadata_json = metadata

    return cluster_info


def refresh_embedding_projection(
    session: Session,
    *,
    embedding_version: str = EMBEDDING_VERSION,
) -> int:
    embeddings = session.scalars(
        select(VideoEmbedding)
        .where(VideoEmbedding.embedding_version == embedding_version)
        .order_by(VideoEmbedding.video_id.asc())
    ).all()
    if not embeddings:
        return 0

    matrix = np.asarray([embedding.vector_json for embedding in embeddings], dtype=np.float32)
    standardized = _standardize_matrix(matrix)
    reduced = _reduce_matrix_for_visualization(standardized)
    coordinates = _compute_projection(reduced)
    _assign_clusters(reduced, embeddings)

    for embedding, (x, y) in zip(embeddings, coordinates, strict=False):
        embedding.projection_x = round(x, 6)
        embedding.projection_y = round(y, 6)

    session.flush()
    return len(embeddings)


def _apply_embedding_to_video(
    session: Session,
    *,
    video: Video,
    embedding_version: str,
    finalized_embedding: _FinalizedEmbedding,
) -> VideoEmbedding:
    embedding = session.get(VideoEmbedding, video.video_id)
    if embedding is None:
        embedding = VideoEmbedding(video_id=video.video_id, embedding_version=embedding_version)
        session.add(embedding)

    embedding.embedding_version = embedding_version
    embedding.vector_json = finalized_embedding.vector
    embedding.normalized_vector_json = finalized_embedding.normalized_vector
    embedding.dominant_event_types = finalized_embedding.dominant_event_types
    embedding.metadata_json = {
        **(embedding.metadata_json or {}),
        "event_type_scores": finalized_embedding.event_type_scores,
        "feature_summary": finalized_embedding.feature_summary,
        "source_filename": video.source_filename,
        "dominant_event_types": finalized_embedding.dominant_event_types,
        "embedding_method": EMBEDDING_VERSION,
        "projection_method": "svd_tsne_cosine",
        "clustering_method": "kmeans_silhouette",
    }
    session.flush()
    return embedding


def index_review_export(
    session: Session,
    *,
    video: Video,
    review_export: ReviewExportData,
    embedding_version: str = EMBEDDING_VERSION,
    refresh_projection: bool = True,
) -> VideoEmbedding:
    raw_embedding = _extract_raw_embedding(review_export)
    finalized_embedding = _finalize_embeddings([raw_embedding])[0]
    embedding = _apply_embedding_to_video(
        session,
        video=video,
        embedding_version=embedding_version,
        finalized_embedding=finalized_embedding,
    )

    if refresh_projection:
        refresh_embedding_projection(session, embedding_version=embedding_version)

    return embedding


def index_video_artifact(
    session: Session,
    *,
    video: Video,
    artifacts_dir: Path,
    embedding_version: str = EMBEDDING_VERSION,
    refresh_projection: bool = True,
) -> VideoEmbedding | None:
    review_export_path = Path(artifacts_dir) / video.video_id / "review_export.json"
    if not review_export_path.exists():
        return None

    review_export = ReviewExportData.model_validate_json(review_export_path.read_text(encoding="utf-8"))
    return index_review_export(
        session,
        video=video,
        review_export=review_export,
        embedding_version=embedding_version,
        refresh_projection=refresh_projection,
    )


def rebuild_embedding_index(
    session: Session,
    *,
    artifacts_dir: Path,
    embedding_version: str = EMBEDDING_VERSION,
) -> EmbeddingIndexBuildResponse:
    videos = session.scalars(
        select(Video).where(Video.status == "completed").order_by(Video.created_at.asc(), Video.video_id.asc())
    ).all()

    indexed_videos = 0
    skipped_videos = 0
    pending_updates: list[tuple[Video, _FinalizedEmbedding]] = []

    raw_embeddings: list[_RawEmbedding] = []
    raw_videos: list[Video] = []
    for video in videos:
        review_export_path = Path(artifacts_dir) / video.video_id / "review_export.json"
        if not review_export_path.exists():
            skipped_videos += 1
            continue
        try:
            review_export = ReviewExportData.model_validate_json(review_export_path.read_text(encoding="utf-8"))
            raw_embeddings.append(_extract_raw_embedding(review_export))
            raw_videos.append(video)
        except Exception:  # noqa: BLE001
            skipped_videos += 1

    finalized_embeddings = _finalize_embeddings(raw_embeddings)
    for video, finalized_embedding in zip(raw_videos, finalized_embeddings, strict=False):
        pending_updates.append((video, finalized_embedding))

    for video, finalized_embedding in pending_updates:
        _apply_embedding_to_video(
            session,
            video=video,
            embedding_version=embedding_version,
            finalized_embedding=finalized_embedding,
        )
        indexed_videos += 1

    refresh_embedding_projection(session, embedding_version=embedding_version)
    session.commit()

    status = "completed" if indexed_videos > 0 else "failed"
    if indexed_videos > 0 and skipped_videos > 0:
        status = "partial"

    return EmbeddingIndexBuildResponse(
        status=status,
        embedding_version=embedding_version,
        indexed_videos=indexed_videos,
        skipped_videos=skipped_videos,
        message=f"Indexed {indexed_videos} completed videos and skipped {skipped_videos}.",
    )


def _build_visualization_labels(points: list[EmbeddingVisualizationPoint]) -> list[EmbeddingVisualizationLabel]:
    grouped_points: dict[int, list[EmbeddingVisualizationPoint]] = defaultdict(list)
    for point in points:
        if point.cluster_id is None or point.cluster_label is None:
            continue
        grouped_points[point.cluster_id].append(point)

    labels: list[EmbeddingVisualizationLabel] = []
    for cluster_id, cluster_points in sorted(grouped_points.items(), key=lambda item: item[0]):
        x = sum(point.x for point in cluster_points) / len(cluster_points)
        y = sum(point.y for point in cluster_points) / len(cluster_points)
        dominant_event_counts = Counter[str]()
        for point in cluster_points:
            dominant_event_counts.update(point.dominant_event_types[:2])

        labels.append(
            EmbeddingVisualizationLabel(
                cluster_id=cluster_id,
                label=cluster_points[0].cluster_label or f"Cluster {cluster_id}",
                x=round(x, 6),
                y=round(y, 6),
                video_count=len(cluster_points),
                dominant_event_types=[event_type for event_type, _ in dominant_event_counts.most_common(3)],
            )
        )

    return labels


def build_visualization_response(
    session: Session,
    *,
    embedding_version: str = EMBEDDING_VERSION,
) -> EmbeddingVisualizationResponse:
    rows = session.execute(
        select(VideoEmbedding, Video)
        .join(Video, Video.video_id == VideoEmbedding.video_id)
        .where(VideoEmbedding.embedding_version == embedding_version)
        .order_by(Video.source_filename.asc(), Video.video_id.asc())
    ).all()

    points: list[EmbeddingVisualizationPoint] = []
    for embedding, video in rows:
        metadata = embedding.metadata_json or {}
        points.append(
            EmbeddingVisualizationPoint(
                video_id=video.video_id,
                source_filename=video.source_filename,
                session_id=video.session_id,
                x=float(embedding.projection_x or 0.0),
                y=float(embedding.projection_y or 0.0),
                cluster_id=int(metadata["cluster_id"]) if isinstance(metadata.get("cluster_id"), int) else None,
                cluster_label=str(metadata["cluster_label"]) if metadata.get("cluster_label") else None,
                all_tags=list(video.all_tags or []),
                dominant_event_types=list(embedding.dominant_event_types or []),
                major_events=_major_events_from_metadata(video.metadata_json or {}),
                has_thumbnail_asset="first_frame_thumbnail_filename" in (video.metadata_json or {}),
            )
        )

    return EmbeddingVisualizationResponse(
        embedding_version=embedding_version,
        total_videos=len(points),
        points=points,
        labels=_build_visualization_labels(points),
    )


def find_similar_videos(
    session: Session,
    *,
    video_id: str,
    limit: int = 8,
    embedding_version: str = EMBEDDING_VERSION,
) -> list[SimilarVideoMatch]:
    target = session.get(VideoEmbedding, video_id)
    if target is None or target.embedding_version != embedding_version:
        return []

    target_vector = np.asarray(target.normalized_vector_json, dtype=np.float32)
    rows = session.execute(
        select(VideoEmbedding, Video)
        .join(Video, Video.video_id == VideoEmbedding.video_id)
        .where(
            VideoEmbedding.embedding_version == embedding_version,
            VideoEmbedding.video_id != video_id,
        )
    ).all()

    scored_rows: list[tuple[float, Video]] = []
    for embedding, video in rows:
        candidate_vector = np.asarray(embedding.normalized_vector_json, dtype=np.float32)
        if target_vector.shape != candidate_vector.shape or candidate_vector.size == 0:
            continue
        similarity = float(np.dot(target_vector, candidate_vector))
        scored_rows.append((similarity, video))

    scored_rows.sort(key=lambda item: (-item[0], item[1].source_filename, item[1].video_id))
    matches: list[SimilarVideoMatch] = []
    for similarity, video in scored_rows[: max(limit, 0)]:
        metadata = video.metadata_json or {}
        matches.append(
            SimilarVideoMatch(
                video_id=video.video_id,
                source_filename=video.source_filename,
                session_id=video.session_id,
                similarity=round(similarity, 6),
                all_tags=list(video.all_tags or []),
                major_events=_major_events_from_metadata(metadata),
                has_thumbnail_asset="first_frame_thumbnail_filename" in metadata,
            )
        )
    return matches
