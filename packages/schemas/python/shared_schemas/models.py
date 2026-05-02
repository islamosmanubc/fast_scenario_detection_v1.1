from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

JobStatus = Literal["queued", "processing", "completed", "failed"]
VideoStatus = Literal["uploaded", "processing", "completed", "failed"]
EventSeverity = Literal["low", "medium", "high", "critical"]
UploadSourceType = Literal["single_video", "video_folder", "review_json"]
ProcessingSessionStatus = Literal["queued", "processing", "completed", "failed", "partial"]
EmbeddingPointType = Literal["video", "event", "time_series"]
EventModelEmbeddingBuildState = Literal["not_started", "queued", "processing", "completed", "partial", "failed"]


class Job(BaseModel):
    job_id: str
    video_id: str | None = None
    session_id: str | None = None
    status: JobStatus
    created_at: datetime
    updated_at: datetime
    message: str | None = None
    progress_pct: float | None = None


class UploadVideoResponse(BaseModel):
    video_id: str
    job_id: str
    status: JobStatus
    message: str


class UploadFolderResponse(BaseModel):
    session_id: str
    status: ProcessingSessionStatus
    total_videos: int
    message: str


class QueueLocalFolderRequest(BaseModel):
    folder_path: str
    display_name: str | None = None
    recursive: bool = True


class ImportReviewResponse(BaseModel):
    video_id: str
    status: VideoStatus
    message: str


class VideoRecord(BaseModel):
    video_id: str
    session_id: str | None = None
    source_filename: str
    storage_path: str | None = None
    duration_sec: float
    fps: float
    status: VideoStatus
    created_at: datetime
    has_embedded_sei: bool
    has_video_asset: bool = True
    has_thumbnail_asset: bool = False
    has_review_export: bool = False
    all_tags: list[str] = Field(default_factory=list)
    metadata: dict[str, object] = Field(default_factory=dict)


class EventRecord(BaseModel):
    event_id: str
    video_id: str
    event_type: str
    start_frame: int
    end_frame: int
    start_time_sec: float
    end_time_sec: float
    confidence: float
    severity: EventSeverity
    tags: list[str] = Field(default_factory=list)
    summary: str
    numeric_evidence: dict[str, object] = Field(default_factory=dict)


class ObjectDetectionBox(BaseModel):
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


class ObjectDetectionFrame(BaseModel):
    frame_seq_no: int
    timestamp_sec: float
    detections: list[ObjectDetectionBox] = Field(default_factory=list)


class VideoObjectDetections(BaseModel):
    video_id: str
    source_fps: float
    sampled_fps: float
    sample_interval_frames: int
    input_width: int
    input_height: int
    confidence_threshold: float
    model_name: str
    inference_dtype: Literal["fp16", "fp32"]
    frames: list[ObjectDetectionFrame] = Field(default_factory=list)


class TimelineEvent(BaseModel):
    event_id: str
    event_type: str
    start_frame: int
    end_frame: int
    start_time_sec: float
    end_time_sec: float
    confidence: float
    severity: EventSeverity
    summary: str


class VideoTimeline(BaseModel):
    video_id: str
    fps: float
    frame_count: int
    duration_sec: float
    events: list[TimelineEvent] = Field(default_factory=list)


class SearchRequest(BaseModel):
    query: str | None = None
    tags: list[str] = Field(default_factory=list)
    limit: int = 20


class SearchResult(BaseModel):
    video_id: str
    event_id: str | None = None
    score: float
    tags: list[str] = Field(default_factory=list)
    summary: str


class SEIFrame(BaseModel):
    frame_seq_no: int
    timestamp_sec: float
    vehicle_speed_mps: float
    steering_wheel_angle: float
    linear_acceleration_mps2_x: float
    linear_acceleration_mps2_y: float
    linear_acceleration_mps2_z: float
    brake_applied: bool
    accelerator_pedal_position: float
    blinker_on_left: bool
    blinker_on_right: bool
    gear_state: str
    heading_deg: float
    autopilot_state: str
    latitude_deg: float | None = None
    longitude_deg: float | None = None
    speed_limit_mps: float | None = None


class MajorEventSummary(BaseModel):
    event_id: str
    event_type: str
    severity: EventSeverity
    confidence: float
    difficulty_rank: int
    start_time_sec: float
    end_time_sec: float
    summary: str


class ProcessingSessionVideoItem(BaseModel):
    video_id: str
    job_id: str
    source_filename: str
    relative_path: str | None = None
    status: JobStatus
    progress_pct: float | None = None
    message: str | None = None
    has_video_asset: bool = True
    has_thumbnail_asset: bool = False
    has_review_export: bool = False
    major_events: list[MajorEventSummary] = Field(default_factory=list)


class ProcessingSessionRecord(BaseModel):
    session_id: str
    source_type: UploadSourceType
    display_name: str
    status: ProcessingSessionStatus
    total_videos: int
    queued_videos: int
    processing_videos: int
    completed_videos: int
    failed_videos: int
    progress_pct: float
    message: str | None = None
    created_at: datetime
    updated_at: datetime
    items: list[ProcessingSessionVideoItem] = Field(default_factory=list)


class ReviewExportData(BaseModel):
    export_version: str = "review-export/v1"
    exported_at: datetime
    video: VideoRecord
    timeline: VideoTimeline
    events: list[EventRecord] = Field(default_factory=list)
    sei_frames: list[SEIFrame] = Field(default_factory=list)
    object_detections: VideoObjectDetections
    major_events: list[MajorEventSummary] = Field(default_factory=list)


class SimilarVideoMatch(BaseModel):
    point_id: str | None = None
    point_type: EmbeddingPointType | None = None
    video_id: str
    source_filename: str
    session_id: str | None = None
    event_id: str | None = None
    event_type: str | None = None
    event_confidence: float | None = None
    event_severity: EventSeverity | None = None
    event_summary: str | None = None
    start_time_sec: float | None = None
    end_time_sec: float | None = None
    embedding_model: str | None = None
    similarity: float
    all_tags: list[str] = Field(default_factory=list)
    major_events: list[MajorEventSummary] = Field(default_factory=list)
    has_thumbnail_asset: bool = False


class EmbeddingVisualizationPoint(BaseModel):
    point_id: str | None = None
    point_type: EmbeddingPointType = "video"
    embedding_model: str | None = None
    video_id: str
    source_filename: str
    session_id: str | None = None
    event_id: str | None = None
    event_type: str | None = None
    event_confidence: float | None = None
    event_severity: EventSeverity | None = None
    event_summary: str | None = None
    start_time_sec: float | None = None
    end_time_sec: float | None = None
    time_bucket_index: int | None = None
    x: float
    y: float
    cluster_id: int | None = None
    cluster_label: str | None = None
    all_tags: list[str] = Field(default_factory=list)
    dominant_event_types: list[str] = Field(default_factory=list)
    major_events: list[MajorEventSummary] = Field(default_factory=list)
    has_thumbnail_asset: bool = False


class EmbeddingVisualizationLabel(BaseModel):
    cluster_id: int
    label: str
    x: float
    y: float
    video_count: int
    dominant_event_types: list[str] = Field(default_factory=list)


class EmbeddingVisualizationResponse(BaseModel):
    embedding_version: str
    total_videos: int
    points: list[EmbeddingVisualizationPoint] = Field(default_factory=list)
    labels: list[EmbeddingVisualizationLabel] = Field(default_factory=list)
    video_points: list[EmbeddingVisualizationPoint] = Field(default_factory=list)
    video_labels: list[EmbeddingVisualizationLabel] = Field(default_factory=list)
    event_points: list[EmbeddingVisualizationPoint] = Field(default_factory=list)
    event_labels: list[EmbeddingVisualizationLabel] = Field(default_factory=list)
    time_series_points: list[EmbeddingVisualizationPoint] = Field(default_factory=list)
    time_series_labels: list[EmbeddingVisualizationLabel] = Field(default_factory=list)


class EmbeddingIndexBuildResponse(BaseModel):
    status: Literal["completed", "partial", "failed"]
    embedding_version: str
    indexed_videos: int
    skipped_videos: int
    message: str


class EventModelEmbeddingBuildStatus(BaseModel):
    status: EventModelEmbeddingBuildState
    task_id: str | None = None
    total_videos: int = 0
    cached_videos: int = 0
    missing_videos: int = 0
    total_event_windows: int = 0
    chronos_event_windows: int = 0
    cosmos_event_windows: int = 0
    complete_event_windows: int = 0
    unavailable_event_windows: int = 0
    resolved_event_windows: int = 0
    processed_videos: int = 0
    current_video_id: str | None = None
    started_at: datetime | None = None
    updated_at: datetime | None = None
    completed_at: datetime | None = None
    message: str
