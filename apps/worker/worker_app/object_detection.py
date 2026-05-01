from __future__ import annotations

import time
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

from shared_config import AppSettings
from shared_vision import VideoDetectionBatch, Yolo26Detector, Yolo26DetectorConfig, sample_video_frames


@lru_cache(maxsize=4)
def _get_yolo26_detector(
    model_name: str,
    device: str,
    use_fp16: bool,
    confidence_threshold: float,
    input_width: int,
    input_height: int,
    batch_size: int,
) -> Yolo26Detector:
    return Yolo26Detector(
        Yolo26DetectorConfig(
            model_name=model_name,
            device=device,
            use_fp16=use_fp16,
            confidence_threshold=confidence_threshold,
            input_width=input_width,
            input_height=input_height,
            batch_size=batch_size,
        )
    )


def run_video_object_detection(
    video_path: str | Path,
    *,
    settings: AppSettings,
    fallback_fps: float,
) -> VideoDetectionBatch:
    detector_name = settings.OBJECT_DETECTOR.lower()
    # This worker currently only implements the YOLO26 path. Normalize any older
    # generic detector setting to YOLO26 instead of failing the whole job.
    detector_aliases = {
        "yolo": "yolo26",
        "yolov26": "yolo26",
        "yolo26": "yolo26",
        "yolo26n": "yolo26",
    }
    detector_name = detector_aliases.get(detector_name, "yolo26")

    sample_start = time.perf_counter()
    sampled_video = sample_video_frames(
        video_path,
        target_fps=settings.OBJECT_DETECTOR_SAMPLE_FPS,
        input_width=settings.OBJECT_DETECTOR_INPUT_WIDTH,
        input_height=settings.OBJECT_DETECTOR_INPUT_HEIGHT,
        fallback_fps=fallback_fps,
    )
    sample_frames_sec = time.perf_counter() - sample_start

    detector = _get_yolo26_detector(
        settings.OBJECT_DETECTOR_MODEL,
        settings.OBJECT_DETECTOR_DEVICE,
        settings.OBJECT_DETECTOR_USE_FP16,
        settings.OBJECT_DETECTOR_CONFIDENCE_THRESHOLD,
        settings.OBJECT_DETECTOR_INPUT_WIDTH,
        settings.OBJECT_DETECTOR_INPUT_HEIGHT,
        settings.OBJECT_DETECTOR_BATCH_SIZE,
    )
    load_start = time.perf_counter()
    detector.load_model()
    load_model_sec = time.perf_counter() - load_start

    detection_batch = detector.detect(sampled_video)
    return replace(
        detection_batch,
        runtime_sec={
            "sample_frames": round(sample_frames_sec, 3),
            "load_model": round(load_model_sec, 3),
            **detection_batch.runtime_sec,
        },
    )
