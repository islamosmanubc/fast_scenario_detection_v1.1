from __future__ import annotations

import json
import math
import hashlib
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
_DYNAMIC_TSNE_POINT_LIMIT = 900
_EVENT_WINDOW_SEC = 8.0
_MODEL_EMBEDDING_CACHE_FILENAME = "event_model_embeddings.json"
_ZVEC_EVENT_DATABASE_VERSION = "zvec-event-vector-database/v2"
_ZVEC_EVENT_DATABASE_DIRNAME = ".zvec_event_vectors"
_ZVEC_EVENT_DATABASE_MANIFEST = ".zvec_event_vectors_manifest.json"
_ZVEC_EVENT_COLLECTION = "events"
_ZVEC_CHRONOS_FIELD = "chronos_dense"
_ZVEC_COSMOS_FIELD = "cosmos_dense"
_CHRONOS_MODEL_NAME = "amazon/chronos-2"
_CHRONOS_POOLING = "mean_variates_tokens"
_COSMOS_MODEL_NAME = "nvidia/Cosmos-Embed1-448p"
_COSMOS_FRAMES_PER_WINDOW = 8
_ZVEC_OUTPUT_FIELDS = [
    "video_id",
    "event_id",
    "source_filename",
    "session_id",
    "event_type",
    "event_confidence",
    "event_severity",
    "event_summary",
    "start_time_sec",
    "end_time_sec",
]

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


@dataclass(slots=True)
class _RawVisualizationPoint:
    point: EmbeddingVisualizationPoint
    vector: list[float]


@dataclass(slots=True)
class _CachedEventEmbeddings:
    chronos_vectors: dict[str, list[float]]
    cosmos_vectors: dict[str, list[float]]
    chronos_model: str
    cosmos_model: str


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


def _severity_score(severity: str) -> float:
    return _SEVERITY_WEIGHTS.get(severity, 0.0)


def _difficulty_rank_from_severity(severity: str) -> int:
    score = _severity_score(severity)
    if score >= 1.0:
        return 5
    if score >= 0.75:
        return 4
    if score >= 0.5:
        return 3
    if score >= 0.25:
        return 2
    return 1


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


def _compute_dynamic_projection(matrix: np.ndarray) -> list[tuple[float, float]]:
    if matrix.shape[0] > _DYNAMIC_TSNE_POINT_LIMIT:
        return _fallback_projection(matrix)
    return _compute_projection(matrix)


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


def _point_primary_event(point: EmbeddingVisualizationPoint) -> str:
    if point.event_type:
        return point.event_type
    if point.dominant_event_types:
        return point.dominant_event_types[0]
    if point.major_events:
        return point.major_events[0].event_type
    if point.all_tags:
        return point.all_tags[0]
    return "baseline_driving"


def _assign_primary_event_clusters(points: list[EmbeddingVisualizationPoint], *, label_suffix: str) -> None:
    event_types = sorted({_point_primary_event(point) for point in points})
    cluster_ids = {event_type: index for index, event_type in enumerate(event_types)}
    for point in points:
        event_type = _point_primary_event(point)
        cluster_id = cluster_ids[event_type]
        point.cluster_id = cluster_id
        point.cluster_label = f"{_display_event_label(event_type)} {label_suffix}"


def _event_to_major_summary(event: object) -> MajorEventSummary:
    severity = str(getattr(event, "severity", "low"))
    if severity not in _SEVERITY_WEIGHTS:
        severity = "low"
    return MajorEventSummary(
        event_id=str(getattr(event, "event_id", "")),
        event_type=str(getattr(event, "event_type", "baseline_driving")),
        severity=severity,  # type: ignore[arg-type]
        confidence=float(getattr(event, "confidence", 0.0)),
        difficulty_rank=_difficulty_rank_from_severity(severity),
        start_time_sec=float(getattr(event, "start_time_sec", 0.0)),
        end_time_sec=float(getattr(event, "end_time_sec", 0.0)),
        summary=str(getattr(event, "summary", "")),
    )


def _major_summary_for_event(review_export: ReviewExportData, event: object) -> MajorEventSummary:
    event_id = str(getattr(event, "event_id", ""))
    for major_event in review_export.major_events:
        if major_event.event_id == event_id:
            return major_event
    return _event_to_major_summary(event)


def _interval_overlap(start: float, end: float, other_start: float, other_end: float) -> float:
    return max(0.0, min(end, other_end) - max(start, other_start))


def _events_overlapping(review_export: ReviewExportData, start: float, end: float) -> list[object]:
    return [
        event
        for event in review_export.events
        if _interval_overlap(start, end, float(event.start_time_sec), float(event.end_time_sec)) > 0.0
    ]


def _event_window_bounds(event: object, duration_sec: float, *, window_sec: float = _EVENT_WINDOW_SEC) -> tuple[float, float]:
    duration_sec = max(float(duration_sec), 0.25)
    if duration_sec <= window_sec:
        return 0.0, duration_sec

    event_start = _clamp(float(getattr(event, "start_time_sec", 0.0)), 0.0, duration_sec)
    event_end = _clamp(float(getattr(event, "end_time_sec", event_start)), event_start, duration_sec)
    event_center = (event_start + event_end) / 2.0
    start = _clamp(event_center - (window_sec / 2.0), 0.0, max(duration_sec - window_sec, 0.0))
    return round(start, 3), round(start + window_sec, 3)


def _numeric_vector(raw_vector: object) -> list[float] | None:
    if not isinstance(raw_vector, list) or not raw_vector:
        return None
    vector: list[float] = []
    for value in raw_vector:
        if not isinstance(value, (int, float)):
            return None
        vector.append(float(value))
    return vector


def _load_event_embedding_cache(artifacts_dir: Path, video_id: str) -> _CachedEventEmbeddings:
    path = Path(artifacts_dir) / video_id / _MODEL_EMBEDDING_CACHE_FILENAME
    if not path.exists():
        return _CachedEventEmbeddings(
            chronos_vectors={},
            cosmos_vectors={},
            chronos_model=_CHRONOS_MODEL_NAME,
            cosmos_model=_COSMOS_MODEL_NAME,
        )

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return _CachedEventEmbeddings(
            chronos_vectors={},
            cosmos_vectors={},
            chronos_model=_CHRONOS_MODEL_NAME,
            cosmos_model=_COSMOS_MODEL_NAME,
        )
    if not isinstance(payload, dict):
        return _CachedEventEmbeddings(
            chronos_vectors={},
            cosmos_vectors={},
            chronos_model=_CHRONOS_MODEL_NAME,
            cosmos_model=_COSMOS_MODEL_NAME,
        )

    chronos_vectors: dict[str, list[float]] = {}
    cosmos_vectors: dict[str, list[float]] = {}
    chronos_cache_current = (
        payload.get("chronos_model") == _CHRONOS_MODEL_NAME
        and payload.get("chronos_pooling") == _CHRONOS_POOLING
    )
    cosmos_cache_current = (
        payload.get("cosmos_model") == _COSMOS_MODEL_NAME
        and payload.get("cosmos_frames_per_window") == _COSMOS_FRAMES_PER_WINDOW
    )
    events = payload.get("events")
    if isinstance(events, list):
        for event_payload in events:
            if not isinstance(event_payload, dict):
                continue
            event_id = event_payload.get("event_id")
            if not isinstance(event_id, str) or not event_id:
                continue
            chronos_vector = _numeric_vector(event_payload.get("chronos_vector"))
            cosmos_vector = _numeric_vector(event_payload.get("cosmos_vector"))
            if chronos_cache_current and chronos_vector is not None:
                chronos_vectors[event_id] = chronos_vector
            if cosmos_cache_current and cosmos_vector is not None:
                cosmos_vectors[event_id] = cosmos_vector

    chronos_model = payload.get("chronos_model") if isinstance(payload, dict) else None
    cosmos_model = payload.get("cosmos_model") if isinstance(payload, dict) else None
    chronos_label = str(chronos_model or _CHRONOS_MODEL_NAME)
    if chronos_cache_current:
        chronos_label = f"{chronos_label} · mean pooling"
    cosmos_label = str(cosmos_model or _COSMOS_MODEL_NAME)
    if cosmos_cache_current:
        cosmos_label = f"{cosmos_label} · {int(payload.get('cosmos_frames_per_window') or _COSMOS_FRAMES_PER_WINDOW)} frames/window"
    return _CachedEventEmbeddings(
        chronos_vectors=chronos_vectors,
        cosmos_vectors=cosmos_vectors,
        chronos_model=chronos_label,
        cosmos_model=cosmos_label,
    )


def _zvec_import() -> Any | None:
    try:
        import zvec  # type: ignore[import-not-found]
    except Exception:  # noqa: BLE001
        return None
    return zvec


def _zvec_database_root(artifacts_dir: Path) -> Path:
    return Path(artifacts_dir) / _ZVEC_EVENT_DATABASE_DIRNAME


def _zvec_manifest_path(artifacts_dir: Path) -> Path:
    return Path(artifacts_dir) / _ZVEC_EVENT_DATABASE_MANIFEST


def _artifact_files_marker(artifacts_dir: Path, filename: str) -> tuple[int, int]:
    count = 0
    latest_mtime_ns = 0
    if not artifacts_dir.exists():
        return count, latest_mtime_ns
    for path in artifacts_dir.glob(f"*/{filename}"):
        try:
            stat_result = path.stat()
        except OSError:
            continue
        count += 1
        latest_mtime_ns = max(latest_mtime_ns, stat_result.st_mtime_ns)
    return count, latest_mtime_ns


def _zvec_source_marker(artifacts_dir: Path) -> dict[str, object]:
    review_export_count, review_export_mtime_ns = _artifact_files_marker(artifacts_dir, "review_export.json")
    model_cache_count, model_cache_mtime_ns = _artifact_files_marker(artifacts_dir, _MODEL_EMBEDDING_CACHE_FILENAME)
    return {
        "database_version": _ZVEC_EVENT_DATABASE_VERSION,
        "review_export_count": review_export_count,
        "review_export_mtime_ns": review_export_mtime_ns,
        "model_cache_count": model_cache_count,
        "model_cache_mtime_ns": model_cache_mtime_ns,
        "chronos_model": _CHRONOS_MODEL_NAME,
        "chronos_pooling": _CHRONOS_POOLING,
        "cosmos_model": _COSMOS_MODEL_NAME,
        "cosmos_frames_per_window": _COSMOS_FRAMES_PER_WINDOW,
        "window_sec": _EVENT_WINDOW_SEC,
    }


def _zvec_manifest_is_current(artifacts_dir: Path) -> bool:
    manifest_path = _zvec_manifest_path(artifacts_dir)
    if not manifest_path.exists():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(manifest, dict):
        return False
    for key, value in _zvec_source_marker(artifacts_dir).items():
        if manifest.get(key) != value:
            return False
    root = _zvec_database_root(artifacts_dir)
    return (root / _ZVEC_EVENT_COLLECTION).exists()


def _event_document_id(video_id: str, event_id: str) -> str:
    digest = hashlib.sha1(f"{video_id}:{event_id}".encode("utf-8")).hexdigest()
    return f"d_{digest}"


def _zvec_event_fields(review_export: ReviewExportData, event: object) -> dict[str, object]:
    start, end = _event_window_bounds(event, float(review_export.video.duration_sec))
    return {
        "video_id": str(review_export.video.video_id),
        "event_id": str(getattr(event, "event_id", "")),
        "source_filename": str(review_export.video.source_filename),
        "session_id": str(review_export.video.session_id or ""),
        "event_type": str(getattr(event, "event_type", "baseline_driving")),
        "event_confidence": float(getattr(event, "confidence", 0.0)),
        "event_severity": str(getattr(event, "severity", "low")),
        "event_summary": str(getattr(event, "summary", "")),
        "start_time_sec": float(start),
        "end_time_sec": float(end),
    }


def _zvec_collection_schema(zvec: Any, *, name: str, vector_fields: dict[str, int]) -> Any:
    return zvec.CollectionSchema(
        name=name,
        fields=[
            zvec.FieldSchema(name="video_id", data_type=zvec.DataType.STRING, index_param=zvec.InvertIndexParam()),
            zvec.FieldSchema(name="event_id", data_type=zvec.DataType.STRING),
            zvec.FieldSchema(name="source_filename", data_type=zvec.DataType.STRING),
            zvec.FieldSchema(name="session_id", data_type=zvec.DataType.STRING, nullable=True),
            zvec.FieldSchema(name="event_type", data_type=zvec.DataType.STRING, index_param=zvec.InvertIndexParam()),
            zvec.FieldSchema(name="event_confidence", data_type=zvec.DataType.FLOAT),
            zvec.FieldSchema(name="event_severity", data_type=zvec.DataType.STRING),
            zvec.FieldSchema(name="event_summary", data_type=zvec.DataType.STRING),
            zvec.FieldSchema(name="start_time_sec", data_type=zvec.DataType.FLOAT),
            zvec.FieldSchema(name="end_time_sec", data_type=zvec.DataType.FLOAT),
        ],
        vectors=[
            zvec.VectorSchema(
                name=field_name,
                data_type=zvec.DataType.VECTOR_FP32,
                dimension=dimension,
                index_param=zvec.FlatIndexParam(metric_type=zvec.MetricType.COSINE),
            )
            for field_name, dimension in vector_fields.items()
        ],
    )


def _zvec_create_collection(zvec: Any, path: Path, *, name: str, vector_fields: dict[str, int]) -> Any:
    path.parent.mkdir(parents=True, exist_ok=True)
    return zvec.create_and_open(
        path=str(path),
        schema=_zvec_collection_schema(zvec, name=name, vector_fields=vector_fields),
        option=zvec.CollectionOption(read_only=False, enable_mmap=True),
    )


def _zvec_safe_status_ok(status: object) -> bool:
    if isinstance(status, dict):
        return int(status.get("code", 0) or 0) == 0
    code = getattr(status, "code", 0)
    try:
        return int(code or 0) == 0
    except (TypeError, ValueError):
        return True


def _zvec_upsert_documents(collection: Any, docs: list[Any]) -> None:
    if not docs:
        return
    batch_size = 1024
    for start in range(0, len(docs), batch_size):
        result = collection.upsert(docs[start : start + batch_size])
        statuses = result if isinstance(result, list) else [result]
        failed = [status for status in statuses if not _zvec_safe_status_ok(status)]
        if failed:
            raise RuntimeError(f"Zvec upsert failed for {len(failed)} documents")


def build_zvec_event_vector_database(artifacts_dir: Path) -> dict[str, object]:
    """Build the persistent Zvec event-vector database from per-video embedding caches."""
    zvec = _zvec_import()
    if zvec is None:
        return {
            "status": "unavailable",
            "zvec_available": False,
            "message": "zvec is not installed; install the shared-retrieval dependency to enable the persistent vector database.",
        }

    artifacts_dir = Path(artifacts_dir)
    event_docs: list[Any] = []
    chronos_dim: int | None = None
    cosmos_dim: int | None = None
    chronos_available_windows = 0
    cosmos_available_windows = 0

    for review_export_path in sorted(artifacts_dir.glob("*/review_export.json")):
        try:
            review_export = ReviewExportData.model_validate_json(review_export_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        cached_embeddings = _load_event_embedding_cache(artifacts_dir, str(review_export.video.video_id))
        for event in review_export.events:
            event_id = str(event.event_id)
            fields = _zvec_event_fields(review_export, event)
            doc_id = _event_document_id(str(review_export.video.video_id), event_id)
            chronos_vector = cached_embeddings.chronos_vectors.get(event_id)
            cosmos_vector = cached_embeddings.cosmos_vectors.get(event_id)
            has_valid_chronos = False
            has_valid_cosmos = False
            if chronos_vector is not None:
                chronos_dim = chronos_dim or len(chronos_vector)
                if len(chronos_vector) == chronos_dim:
                    chronos_available_windows += 1
                    has_valid_chronos = True
            if cosmos_vector is not None:
                cosmos_dim = cosmos_dim or len(cosmos_vector)
                if len(cosmos_vector) == cosmos_dim:
                    cosmos_available_windows += 1
                    has_valid_cosmos = True
            if has_valid_chronos and has_valid_cosmos:
                event_docs.append(
                    zvec.Doc(
                        id=doc_id,
                        vectors={
                            _ZVEC_CHRONOS_FIELD: chronos_vector,
                            _ZVEC_COSMOS_FIELD: cosmos_vector,
                        },
                        fields=fields,
                    )
                )

    chronos_dim = chronos_dim or 1
    cosmos_dim = cosmos_dim or 1
    root = _zvec_database_root(artifacts_dir)
    if root.exists():
        shutil.rmtree(root)
    manifest_path = _zvec_manifest_path(artifacts_dir)
    if manifest_path.exists():
        manifest_path.unlink()

    event_collection = _zvec_create_collection(
        zvec,
        root / _ZVEC_EVENT_COLLECTION,
        name="event_vector_windows",
        vector_fields={_ZVEC_CHRONOS_FIELD: chronos_dim, _ZVEC_COSMOS_FIELD: cosmos_dim},
    )

    _zvec_upsert_documents(event_collection, event_docs)
    event_collection.optimize()

    manifest = {
        **_zvec_source_marker(artifacts_dir),
        "zvec_available": True,
        "event_documents": len(event_docs),
        "chronos_documents": len(event_docs),
        "cosmos_documents": len(event_docs),
        "multi_vector_documents": len(event_docs),
        "chronos_available_windows": chronos_available_windows,
        "cosmos_available_windows": cosmos_available_windows,
        "unindexed_cosmos_only_windows": max(cosmos_available_windows - len(event_docs), 0),
        "chronos_dimension": chronos_dim,
        "cosmos_dimension": cosmos_dim,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return {"status": "completed", **manifest}


def _zvec_open_event_collection(artifacts_dir: Path) -> Any | None:
    zvec = _zvec_import()
    if zvec is None or not _zvec_manifest_is_current(artifacts_dir):
        return None
    try:
        return zvec.open(
            path=str(_zvec_database_root(artifacts_dir) / _ZVEC_EVENT_COLLECTION),
            option=zvec.CollectionOption(read_only=True, enable_mmap=True),
        )
    except Exception:  # noqa: BLE001
        return None


def _zvec_doc_fields(doc: object) -> dict[str, object]:
    if isinstance(doc, dict):
        fields = doc.get("fields")
    else:
        fields = getattr(doc, "fields", None)
    return fields if isinstance(fields, dict) else {}


def _zvec_doc_score(doc: object) -> float:
    if isinstance(doc, dict):
        score = doc.get("score", 0.0)
    else:
        score = getattr(doc, "score", 0.0)
    try:
        return float(score)
    except (TypeError, ValueError):
        return 0.0


def _zvec_result_matches(
    session: Session,
    *,
    docs: list[object],
    target_video_id: str,
    response_point_type: str,
    embedding_model: str,
    limit: int,
    cosine_distance_score: bool = False,
) -> list[SimilarVideoMatch]:
    videos = {
        video.video_id: video
        for video in session.scalars(select(Video).where(Video.status == "completed")).all()
    }

    selected_matches: list[SimilarVideoMatch] = []
    selected_video_ids: set[str] = set()
    for doc in docs:
        fields = _zvec_doc_fields(doc)
        candidate_video_id = str(fields.get("video_id") or "")
        candidate_event_id = str(fields.get("event_id") or "")
        if not candidate_video_id or not candidate_event_id:
            continue
        if candidate_video_id == target_video_id or candidate_video_id in selected_video_ids:
            continue

        video = videos.get(candidate_video_id)
        if video is None:
            continue
        source_filename = str(fields.get("source_filename") or video.source_filename)
        start = float(fields.get("start_time_sec") or 0.0)
        end = float(fields.get("end_time_sec") or start)
        event_type = str(fields.get("event_type") or "baseline_driving")
        event_summary = str(fields.get("event_summary") or "")
        event_severity = str(fields.get("event_severity") or "low")
        if event_severity not in _SEVERITY_WEIGHTS:
            event_severity = "low"
        confidence = float(fields.get("event_confidence") or 0.0)
        score = _zvec_doc_score(doc)
        if cosine_distance_score:
            score = 1.0 - score
        metadata = video.metadata_json or {}
        selected_video_ids.add(candidate_video_id)
        selected_matches.append(
            SimilarVideoMatch(
                point_id=f"{'event' if response_point_type == 'event' else 'time'}:{candidate_event_id}",
                point_type=response_point_type,  # type: ignore[arg-type]
                video_id=candidate_video_id,
                source_filename=source_filename,
                session_id=video.session_id,
                event_id=candidate_event_id,
                event_type=event_type,
                event_confidence=confidence,
                event_severity=event_severity,  # type: ignore[arg-type]
                event_summary=event_summary,
                start_time_sec=round(start, 3),
                end_time_sec=round(end, 3),
                embedding_model=embedding_model,
                similarity=round(score, 6),
                all_tags=list(video.all_tags or []),
                major_events=[
                    MajorEventSummary(
                        event_id=candidate_event_id,
                        event_type=event_type,
                        severity=event_severity,  # type: ignore[arg-type]
                        confidence=confidence,
                        difficulty_rank=_difficulty_rank_from_severity(event_severity),
                        start_time_sec=round(start, 3),
                        end_time_sec=round(end, 3),
                        summary=event_summary,
                    )
                ],
                has_thumbnail_asset="first_frame_thumbnail_filename" in metadata,
            )
        )
        if len(selected_matches) >= limit:
            break
    return selected_matches


def _query_zvec_event_windows(
    session: Session,
    *,
    video_id: str,
    event_id: str,
    point_type: str,
    artifacts_dir: Path,
    limit: int,
) -> list[SimilarVideoMatch] | None:
    match_limit = max(limit, 0)
    if match_limit <= 0:
        return []

    target_cache = _load_event_embedding_cache(Path(artifacts_dir), video_id)
    candidate_topk = max(match_limit * 12, 64)
    try:
        if point_type == "event":
            target_vector = target_cache.cosmos_vectors.get(event_id)
            collection = _zvec_open_event_collection(Path(artifacts_dir))
            if target_vector is None or collection is None:
                return None
            zvec = _zvec_import()
            if zvec is None:
                return None
            docs = collection.query(
                zvec.VectorQuery(field_name=_ZVEC_COSMOS_FIELD, vector=target_vector),
                topk=candidate_topk,
                output_fields=_ZVEC_OUTPUT_FIELDS,
            )
            return _zvec_result_matches(
                session,
                docs=list(docs),
                target_video_id=video_id,
                response_point_type="event",
                embedding_model=f"{_COSMOS_MODEL_NAME} · {_COSMOS_FRAMES_PER_WINDOW} frames/window · zvec",
                limit=match_limit,
                cosine_distance_score=True,
            )
        if point_type == "time_series":
            target_vector = target_cache.chronos_vectors.get(event_id)
            collection = _zvec_open_event_collection(Path(artifacts_dir))
            if target_vector is None or collection is None:
                return None
            zvec = _zvec_import()
            if zvec is None:
                return None
            docs = collection.query(
                zvec.VectorQuery(field_name=_ZVEC_CHRONOS_FIELD, vector=target_vector),
                topk=candidate_topk,
                output_fields=_ZVEC_OUTPUT_FIELDS,
            )
            return _zvec_result_matches(
                session,
                docs=list(docs),
                target_video_id=video_id,
                response_point_type="time_series",
                embedding_model=f"{_CHRONOS_MODEL_NAME} · mean pooling · zvec",
                limit=match_limit,
                cosine_distance_score=True,
            )
        if point_type == "multi_vector":
            chronos_vector = target_cache.chronos_vectors.get(event_id)
            cosmos_vector = target_cache.cosmos_vectors.get(event_id)
            collection = _zvec_open_event_collection(Path(artifacts_dir))
            if chronos_vector is None or cosmos_vector is None or collection is None:
                return None
            zvec = _zvec_import()
            if zvec is None:
                return None
            docs = collection.query(
                topk=candidate_topk,
                vectors=[
                    zvec.VectorQuery(field_name=_ZVEC_CHRONOS_FIELD, vector=chronos_vector),
                    zvec.VectorQuery(field_name=_ZVEC_COSMOS_FIELD, vector=cosmos_vector),
                ],
                reranker=zvec.RrfReRanker(topn=candidate_topk),
                output_fields=_ZVEC_OUTPUT_FIELDS,
            )
            return _zvec_result_matches(
                session,
                docs=list(docs),
                target_video_id=video_id,
                response_point_type="event",
                embedding_model="Chronos + Cosmos · RRF · zvec",
                limit=match_limit,
            )
    except Exception:  # noqa: BLE001
        return None
    return None


def _top_event_types_for_interval(review_export: ReviewExportData, start: float, end: float) -> list[str]:
    interval_duration = max(end - start, 1e-6)
    scores = Counter[str]()
    for event in _events_overlapping(review_export, start, end):
        overlap = _interval_overlap(start, end, float(event.start_time_sec), float(event.end_time_sec))
        scores[event.event_type] += _safe_ratio(overlap, interval_duration) * (
            0.5 + 0.3 * _severity_score(event.severity) + 0.2 * float(event.confidence)
        )
    return [event_type for event_type, score in scores.most_common(3) if score > 0.0]


def _align_visualization_vector_space(raw_points: list[_RawVisualizationPoint]) -> None:
    vector_lengths = {len(raw.vector) for raw in raw_points}
    if len(vector_lengths) <= 1:
        return

    max_length = max(vector_lengths)
    for raw in raw_points:
        if len(raw.vector) < max_length:
            raw.vector = raw.vector + [0.0] * (max_length - len(raw.vector))


def _project_raw_visualization_points(
    raw_points: list[_RawVisualizationPoint],
    *,
    label_suffix: str,
) -> list[EmbeddingVisualizationPoint]:
    if not raw_points:
        return []

    _align_visualization_vector_space(raw_points)
    matrix = np.asarray([raw.vector for raw in raw_points], dtype=np.float32)
    standardized = _standardize_matrix(matrix)
    reduced = _reduce_matrix_for_visualization(standardized)
    coordinates = _compute_dynamic_projection(reduced)

    points: list[EmbeddingVisualizationPoint] = []
    for raw, (x, y) in zip(raw_points, coordinates, strict=False):
        raw.point.x = round(float(x), 6)
        raw.point.y = round(float(y), 6)
        points.append(raw.point)

    _assign_primary_event_clusters(points, label_suffix=label_suffix)
    return points


def _build_event_visualization_points(
    rows: list[tuple[VideoEmbedding, Video]],
    *,
    artifacts_dir: Path | None,
) -> list[EmbeddingVisualizationPoint]:
    if artifacts_dir is None:
        return []

    raw_points: list[_RawVisualizationPoint] = []
    for _, video in rows:
        review_export_path = Path(artifacts_dir) / video.video_id / "review_export.json"
        if not review_export_path.exists():
            continue
        try:
            review_export = ReviewExportData.model_validate_json(review_export_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue

        cached_embeddings = _load_event_embedding_cache(Path(artifacts_dir), video.video_id)
        metadata = video.metadata_json or {}
        for event in review_export.events:
            start, end = _event_window_bounds(event, float(review_export.video.duration_sec))
            major_event = _major_summary_for_event(review_export, event)
            cached_vector = cached_embeddings.cosmos_vectors.get(event.event_id)
            if cached_vector is None or event.event_id not in cached_embeddings.chronos_vectors:
                continue
            raw_points.append(
                _RawVisualizationPoint(
                    point=EmbeddingVisualizationPoint(
                        point_id=f"event:{event.event_id}",
                        point_type="event",
                        embedding_model=cached_embeddings.cosmos_model,
                        video_id=video.video_id,
                        source_filename=video.source_filename,
                        session_id=video.session_id,
                        event_id=event.event_id,
                        event_type=event.event_type,
                        event_confidence=float(event.confidence),
                        event_severity=event.severity,
                        event_summary=event.summary,
                        start_time_sec=start,
                        end_time_sec=end,
                        x=0.0,
                        y=0.0,
                        all_tags=list(video.all_tags or []),
                        dominant_event_types=[event.event_type],
                        major_events=[major_event],
                        has_thumbnail_asset="first_frame_thumbnail_filename" in metadata,
                    ),
                    vector=cached_vector,
                )
            )

    return _project_raw_visualization_points(raw_points, label_suffix="Cosmos Video")


def _build_time_series_visualization_points(
    rows: list[tuple[VideoEmbedding, Video]],
    *,
    artifacts_dir: Path | None,
) -> list[EmbeddingVisualizationPoint]:
    if artifacts_dir is None:
        return []

    raw_points: list[_RawVisualizationPoint] = []
    for _, video in rows:
        review_export_path = Path(artifacts_dir) / video.video_id / "review_export.json"
        if not review_export_path.exists():
            continue
        try:
            review_export = ReviewExportData.model_validate_json(review_export_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue

        cached_embeddings = _load_event_embedding_cache(Path(artifacts_dir), video.video_id)
        metadata = video.metadata_json or {}
        for event_index, event in enumerate(review_export.events):
            start, end = _event_window_bounds(event, float(review_export.video.duration_sec))
            dominant_event_types = _top_event_types_for_interval(review_export, start, end)
            if not dominant_event_types:
                dominant_event_types = [event.event_type]
            overlapping_events = _events_overlapping(review_export, start, end)
            major_events = [_major_summary_for_event(review_export, event) for event in overlapping_events[:3]]
            if not major_events:
                major_events = [_major_summary_for_event(review_export, event)]
            cached_vector = cached_embeddings.chronos_vectors.get(event.event_id)
            if cached_vector is None or event.event_id not in cached_embeddings.cosmos_vectors:
                continue
            raw_points.append(
                _RawVisualizationPoint(
                    point=EmbeddingVisualizationPoint(
                        point_id=f"time:{event.event_id}",
                        point_type="time_series",
                        embedding_model=cached_embeddings.chronos_model,
                        video_id=video.video_id,
                        source_filename=video.source_filename,
                        session_id=video.session_id,
                        event_id=event.event_id,
                        event_type=dominant_event_types[0],
                        event_confidence=float(event.confidence),
                        event_severity=event.severity,
                        event_summary=event.summary,
                        start_time_sec=round(start, 3),
                        end_time_sec=round(end, 3),
                        time_bucket_index=event_index,
                        x=0.0,
                        y=0.0,
                        all_tags=list(video.all_tags or []),
                        dominant_event_types=dominant_event_types,
                        major_events=major_events,
                        has_thumbnail_asset="first_frame_thumbnail_filename" in metadata,
                    ),
                    vector=cached_vector,
                )
            )

    return _project_raw_visualization_points(raw_points, label_suffix="Chronos")


def build_visualization_response(
    session: Session,
    *,
    artifacts_dir: Path | None = None,
    embedding_version: str = EMBEDDING_VERSION,
) -> EmbeddingVisualizationResponse:
    rows = session.execute(
        select(VideoEmbedding, Video)
        .join(Video, Video.video_id == VideoEmbedding.video_id)
        .where(VideoEmbedding.embedding_version == embedding_version)
        .order_by(Video.source_filename.asc(), Video.video_id.asc())
    ).all()
    if artifacts_dir is not None:
        rows = [
            (embedding, video)
            for embedding, video in rows
            if (Path(artifacts_dir) / video.video_id / "review_export.json").exists()
        ]

    video_points: list[EmbeddingVisualizationPoint] = []
    for embedding, video in rows:
        metadata = embedding.metadata_json or {}
        video_points.append(
            EmbeddingVisualizationPoint(
                point_id=f"video:{video.video_id}",
                point_type="video",
                embedding_model=embedding_version,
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

    video_labels = _build_visualization_labels(video_points)
    event_points = _build_event_visualization_points(rows, artifacts_dir=artifacts_dir)
    event_labels = _build_visualization_labels(event_points)
    time_series_points = _build_time_series_visualization_points(rows, artifacts_dir=artifacts_dir)
    time_series_labels = _build_visualization_labels(time_series_points)
    default_points = event_points or video_points
    default_labels = event_labels if event_points else video_labels

    return EmbeddingVisualizationResponse(
        embedding_version=embedding_version,
        total_videos=len(video_points),
        points=default_points,
        labels=default_labels,
        video_points=video_points,
        video_labels=video_labels,
        event_points=event_points,
        event_labels=event_labels,
        time_series_points=time_series_points,
        time_series_labels=time_series_labels,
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


def _normalized_similarity_vector(vector: list[float]) -> np.ndarray | None:
    values = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(values))
    if values.size == 0 or norm <= 0.0 or not np.isfinite(norm):
        return None
    return values / norm


def find_similar_event_windows(
    session: Session,
    *,
    video_id: str,
    event_id: str,
    point_type: str,
    artifacts_dir: Path,
    limit: int = 8,
) -> list[SimilarVideoMatch]:
    if point_type not in {"event", "time_series", "multi_vector"}:
        return []

    target_cache = _load_event_embedding_cache(Path(artifacts_dir), video_id)
    target_chronos_vector = target_cache.chronos_vectors.get(event_id)
    target_cosmos_vector = target_cache.cosmos_vectors.get(event_id)
    if target_chronos_vector is None or target_cosmos_vector is None:
        return []

    zvec_matches = _query_zvec_event_windows(
        session,
        video_id=video_id,
        event_id=event_id,
        point_type=point_type,
        artifacts_dir=Path(artifacts_dir),
        limit=limit,
    )
    if zvec_matches is not None:
        return zvec_matches
    if point_type == "multi_vector":
        return []

    target_vector = target_cosmos_vector if point_type == "event" else target_chronos_vector

    target = _normalized_similarity_vector(target_vector)
    if target is None:
        return []

    videos = session.scalars(
        select(Video).where(Video.status == "completed").order_by(Video.source_filename.asc(), Video.video_id.asc())
    ).all()

    scored_matches: list[tuple[float, str, float, float, SimilarVideoMatch]] = []
    for video in videos:
        if video.video_id == video_id:
            continue

        review_export_path = Path(artifacts_dir) / video.video_id / "review_export.json"
        if not review_export_path.exists():
            continue
        try:
            review_export = ReviewExportData.model_validate_json(review_export_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue

        cached_embeddings = _load_event_embedding_cache(Path(artifacts_dir), video.video_id)
        vectors = cached_embeddings.cosmos_vectors if point_type == "event" else cached_embeddings.chronos_vectors
        embedding_model = cached_embeddings.cosmos_model if point_type == "event" else cached_embeddings.chronos_model
        metadata = video.metadata_json or {}
        for event_index, event in enumerate(review_export.events):
            cached_vector = vectors.get(event.event_id)
            if (
                cached_vector is None
                or event.event_id not in cached_embeddings.chronos_vectors
                or event.event_id not in cached_embeddings.cosmos_vectors
            ):
                continue
            candidate = _normalized_similarity_vector(cached_vector)
            if candidate is None or candidate.shape != target.shape:
                continue

            start, end = _event_window_bounds(event, float(review_export.video.duration_sec))
            if point_type == "event":
                event_type = event.event_type
                major_events = [_major_summary_for_event(review_export, event)]
                point_id = f"event:{event.event_id}"
            else:
                dominant_event_types = _top_event_types_for_interval(review_export, start, end)
                event_type = dominant_event_types[0] if dominant_event_types else event.event_type
                overlapping_events = _events_overlapping(review_export, start, end)
                major_events = [_major_summary_for_event(review_export, item) for item in overlapping_events[:3]]
                if not major_events:
                    major_events = [_major_summary_for_event(review_export, event)]
                point_id = f"time:{event.event_id}"

            similarity = float(np.dot(target, candidate))
            scored_matches.append(
                (
                    similarity,
                    video.source_filename,
                    start,
                    end,
                    SimilarVideoMatch(
                        point_id=point_id,
                        point_type=point_type,  # type: ignore[arg-type]
                        video_id=video.video_id,
                        source_filename=video.source_filename,
                        session_id=video.session_id,
                        event_id=event.event_id,
                        event_type=event_type,
                        event_confidence=float(event.confidence),
                        event_severity=event.severity,
                        event_summary=event.summary,
                        start_time_sec=round(start, 3),
                        end_time_sec=round(end, 3),
                        embedding_model=embedding_model,
                        similarity=round(similarity, 6),
                        all_tags=list(video.all_tags or []),
                        major_events=major_events,
                        has_thumbnail_asset="first_frame_thumbnail_filename" in metadata,
                    ),
                )
            )

    match_limit = max(limit, 0)
    if match_limit <= 0:
        return []

    scored_matches.sort(key=lambda item: (-item[0], item[1], item[2], item[4].video_id))
    selected_matches: list[SimilarVideoMatch] = []
    selected_video_ids: set[str] = set()
    for _, _, _, _, match in scored_matches:
        if match.video_id in selected_video_ids:
            continue
        selected_video_ids.add(match.video_id)
        selected_matches.append(match)
        if len(selected_matches) >= match_limit:
            break
    return selected_matches
