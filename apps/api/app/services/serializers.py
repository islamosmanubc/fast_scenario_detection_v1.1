from __future__ import annotations

from shared_schemas import (
    EventRecord,
    Job,
    ObjectDetectionBox,
    ObjectDetectionFrame,
    SEIFrame,
    TimelineEvent,
    VideoObjectDetections,
    VideoRecord,
)
from shared_db.models import Event, Job as JobModel, ObjectDetection, SeiFrame, Video


def to_job(job: JobModel) -> Job:
    return Job(
        job_id=job.job_id,
        video_id=job.video_id,
        status=job.status,
        created_at=job.created_at,
        updated_at=job.updated_at,
        message=job.message,
        progress_pct=job.progress_pct,
    )


def to_video(video: Video) -> VideoRecord:
    return VideoRecord(
        video_id=video.video_id,
        source_filename=video.source_filename,
        storage_path=video.storage_path,
        duration_sec=video.duration_sec,
        fps=video.fps,
        status=video.status,
        created_at=video.created_at,
        has_embedded_sei=video.has_embedded_sei,
        all_tags=list(video.all_tags or []),
        metadata={k: v for k, v in (video.metadata_json or {}).items()},
    )


def to_event(event: Event) -> EventRecord:
    return EventRecord(
        event_id=event.event_id,
        video_id=event.video_id,
        event_type=event.event_type,
        start_frame=event.start_frame,
        end_frame=event.end_frame,
        start_time_sec=event.start_time_sec,
        end_time_sec=event.end_time_sec,
        confidence=event.confidence,
        severity=event.severity,  # type: ignore[arg-type]
        tags=list(event.tags or []),
        summary=event.summary,
        numeric_evidence={k: v for k, v in (event.numeric_evidence or {}).items()},
    )


def to_timeline_event(event: Event) -> TimelineEvent:
    return TimelineEvent(
        event_id=event.event_id,
        event_type=event.event_type,
        start_frame=event.start_frame,
        end_frame=event.end_frame,
        start_time_sec=event.start_time_sec,
        end_time_sec=event.end_time_sec,
        confidence=event.confidence,
        severity=event.severity,  # type: ignore[arg-type]
        summary=event.summary,
    )


def to_sei_frame(frame: SeiFrame) -> SEIFrame:
    return SEIFrame(
        frame_seq_no=frame.frame_seq_no,
        timestamp_sec=frame.timestamp_sec,
        vehicle_speed_mps=frame.vehicle_speed_mps,
        steering_wheel_angle=frame.steering_wheel_angle,
        linear_acceleration_mps2_x=frame.linear_acceleration_mps2_x,
        linear_acceleration_mps2_y=frame.linear_acceleration_mps2_y,
        linear_acceleration_mps2_z=frame.linear_acceleration_mps2_z,
        brake_applied=frame.brake_applied,
        accelerator_pedal_position=frame.accelerator_pedal_position,
        blinker_on_left=frame.blinker_on_left,
        blinker_on_right=frame.blinker_on_right,
        gear_state=frame.gear_state,
        heading_deg=frame.heading_deg,
        autopilot_state=frame.autopilot_state,
        latitude_deg=frame.latitude_deg,
        longitude_deg=frame.longitude_deg,
        speed_limit_mps=frame.speed_limit_mps,
    )


def to_video_object_detections(
    video: Video,
    detections: list[ObjectDetection],
) -> VideoObjectDetections:
    metadata = video.metadata_json or {}
    grouped_frames: list[ObjectDetectionFrame] = []
    current_frame_seq_no: int | None = None
    current_timestamp_sec = 0.0
    current_detections: list[ObjectDetectionBox] = []

    for detection in detections:
        if current_frame_seq_no is None or detection.frame_seq_no != current_frame_seq_no:
            if current_frame_seq_no is not None:
                grouped_frames.append(
                    ObjectDetectionFrame(
                        frame_seq_no=current_frame_seq_no,
                        timestamp_sec=current_timestamp_sec,
                        detections=current_detections,
                    )
                )
            current_frame_seq_no = detection.frame_seq_no
            current_timestamp_sec = detection.timestamp_sec
            current_detections = []

        current_detections.append(
            ObjectDetectionBox(
                class_name=detection.class_name,
                confidence=detection.confidence,
                x1=detection.x1,
                y1=detection.y1,
                x2=detection.x2,
                y2=detection.y2,
            )
        )

    if current_frame_seq_no is not None:
        grouped_frames.append(
            ObjectDetectionFrame(
                frame_seq_no=current_frame_seq_no,
                timestamp_sec=current_timestamp_sec,
                detections=current_detections,
            )
        )

    inference_dtype = str(metadata.get("object_detection_inference_dtype", "fp16")).lower()
    if inference_dtype not in {"fp16", "fp32"}:
        inference_dtype = "fp16"

    return VideoObjectDetections(
        video_id=video.video_id,
        source_fps=float(metadata.get("source_video_fps", video.fps)),
        sampled_fps=float(metadata.get("object_detection_sampled_fps", 0.0)),
        sample_interval_frames=int(metadata.get("object_detection_sample_interval_frames", 1)),
        input_width=int(metadata.get("object_detection_input_width", 640)),
        input_height=int(metadata.get("object_detection_input_height", 480)),
        confidence_threshold=float(metadata.get("object_detection_confidence_threshold", 0.3)),
        model_name=str(metadata.get("object_detection_model", "")),
        inference_dtype=inference_dtype,  # type: ignore[arg-type]
        frames=grouped_frames,
    )
