from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

JobStatus = Literal["queued", "processing", "completed", "failed"]
VideoStatus = Literal["uploaded", "processing", "completed", "failed"]
EventSeverity = Literal["low", "medium", "high", "critical"]


class Job(BaseModel):
    job_id: str
    video_id: str | None = None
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


class VideoRecord(BaseModel):
    video_id: str
    source_filename: str
    storage_path: str | None = None
    duration_sec: float
    fps: float
    status: VideoStatus
    created_at: datetime
    has_embedded_sei: bool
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
