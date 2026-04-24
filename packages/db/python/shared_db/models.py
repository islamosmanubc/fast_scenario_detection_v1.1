from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class ProcessingSession(Base):
    __tablename__ = "processing_sessions"

    session_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False, default="video_folder")
    display_name: Mapped[str] = mapped_column(String(512), nullable=False)
    total_items: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    metadata_json: Mapped[dict[str, object]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        onupdate=utc_now,
        nullable=False,
    )

    videos: Mapped[list["Video"]] = relationship(back_populates="session")
    jobs: Mapped[list["Job"]] = relationship(back_populates="session")


class Video(Base):
    __tablename__ = "videos"

    video_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    session_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("processing_sessions.session_id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    source_filename: Mapped[str] = mapped_column(String(512), nullable=False)
    storage_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="uploaded")
    duration_sec: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    fps: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    has_embedded_sei: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    all_tags: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    metadata_json: Mapped[dict[str, object]] = mapped_column(JSON, nullable=False, default=dict)
    processing_version: Mapped[str] = mapped_column(String(64), nullable=False, default="m1-v1")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        onupdate=utc_now,
        nullable=False,
    )

    session: Mapped[ProcessingSession | None] = relationship(back_populates="videos")
    jobs: Mapped[list["Job"]] = relationship(back_populates="video", cascade="all, delete-orphan")
    events: Mapped[list[Event]] = relationship(back_populates="video", cascade="all, delete-orphan")
    sei_frames: Mapped[list[SeiFrame]] = relationship(
        back_populates="video",
        cascade="all, delete-orphan",
    )
    object_detections: Mapped[list[ObjectDetection]] = relationship(
        back_populates="video",
        cascade="all, delete-orphan",
    )
    embedding: Mapped["VideoEmbedding | None"] = relationship(
        back_populates="video",
        cascade="all, delete-orphan",
        uselist=False,
    )


class Job(Base):
    __tablename__ = "jobs"

    job_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    session_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("processing_sessions.session_id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    video_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("videos.video_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="queued")
    message: Mapped[str | None] = mapped_column(Text, nullable=True)
    progress_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        onupdate=utc_now,
        nullable=False,
    )

    session: Mapped[ProcessingSession | None] = relationship(back_populates="jobs")
    video: Mapped[Video] = relationship(back_populates="jobs")


class Event(Base):
    __tablename__ = "events"

    event_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    video_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("videos.video_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    event_type: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    start_frame: Mapped[int] = mapped_column(Integer, nullable=False)
    end_frame: Mapped[int] = mapped_column(Integer, nullable=False)
    start_time_sec: Mapped[float] = mapped_column(Float, nullable=False)
    end_time_sec: Mapped[float] = mapped_column(Float, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    severity: Mapped[str] = mapped_column(String(16), nullable=False)
    tags: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    numeric_evidence: Mapped[dict[str, object]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    video: Mapped[Video] = relationship(back_populates="events")


class SeiFrame(Base):
    __tablename__ = "sei_frames"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("videos.video_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    frame_seq_no: Mapped[int] = mapped_column(Integer, nullable=False)
    timestamp_sec: Mapped[float] = mapped_column(Float, nullable=False)
    vehicle_speed_mps: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    steering_wheel_angle: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    linear_acceleration_mps2_x: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    linear_acceleration_mps2_y: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    linear_acceleration_mps2_z: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    brake_applied: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    accelerator_pedal_position: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    blinker_on_left: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    blinker_on_right: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    gear_state: Mapped[str] = mapped_column(String(32), nullable=False, default="GEAR_DRIVE")
    heading_deg: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    autopilot_state: Mapped[str] = mapped_column(String(32), nullable=False, default="NONE")
    latitude_deg: Mapped[float | None] = mapped_column(Float, nullable=True)
    longitude_deg: Mapped[float | None] = mapped_column(Float, nullable=True)
    speed_limit_mps: Mapped[float | None] = mapped_column(Float, nullable=True)
    raw_payload: Mapped[dict[str, object]] = mapped_column(JSON, nullable=False, default=dict)

    video: Mapped[Video] = relationship(back_populates="sei_frames")


class ObjectDetection(Base):
    __tablename__ = "object_detections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("videos.video_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    frame_seq_no: Mapped[int] = mapped_column(Integer, nullable=False)
    timestamp_sec: Mapped[float] = mapped_column(Float, nullable=False)
    class_name: Mapped[str] = mapped_column(String(128), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    x1: Mapped[float] = mapped_column(Float, nullable=False)
    y1: Mapped[float] = mapped_column(Float, nullable=False)
    x2: Mapped[float] = mapped_column(Float, nullable=False)
    y2: Mapped[float] = mapped_column(Float, nullable=False)
    input_width: Mapped[int] = mapped_column(Integer, nullable=False)
    input_height: Mapped[int] = mapped_column(Integer, nullable=False)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    inference_dtype: Mapped[str] = mapped_column(String(16), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    video: Mapped[Video] = relationship(back_populates="object_detections")


class VideoEmbedding(Base):
    __tablename__ = "video_embeddings"

    video_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("videos.video_id", ondelete="CASCADE"),
        primary_key=True,
    )
    embedding_version: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    vector_json: Mapped[list[float]] = mapped_column(JSON, nullable=False, default=list)
    normalized_vector_json: Mapped[list[float]] = mapped_column(JSON, nullable=False, default=list)
    dominant_event_types: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    projection_x: Mapped[float | None] = mapped_column(Float, nullable=True)
    projection_y: Mapped[float | None] = mapped_column(Float, nullable=True)
    metadata_json: Mapped[dict[str, object]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        onupdate=utc_now,
        nullable=False,
    )

    video: Mapped[Video] = relationship(back_populates="embedding")
