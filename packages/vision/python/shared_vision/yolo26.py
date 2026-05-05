from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class SampledVideoFrame:
    frame_seq_no: int
    timestamp_sec: float
    image: np.ndarray


@dataclass(frozen=True)
class SampledVideoBatch:
    source_fps: float
    frame_count: int
    sample_interval_frames: int
    sampled_fps: float
    input_width: int
    input_height: int
    frames: list[SampledVideoFrame]


@dataclass(frozen=True)
class DetectedBox:
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True)
class DetectedFrame:
    frame_seq_no: int
    timestamp_sec: float
    detections: list[DetectedBox]


@dataclass(frozen=True)
class VideoDetectionBatch:
    source_fps: float
    frame_count: int
    sample_interval_frames: int
    sampled_fps: float
    input_width: int
    input_height: int
    confidence_threshold: float
    model_name: str
    inference_dtype: str
    frames: list[DetectedFrame]
    runtime_sec: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Yolo26DetectorConfig:
    model_name: str = "yolo26n.pt"
    device: str = "cuda:0"
    use_fp16: bool = True
    confidence_threshold: float = 0.3
    input_width: int = 640
    input_height: int = 480
    batch_size: int = 8


def compute_sample_interval_frames(source_fps: float, target_fps: float) -> int:
    if target_fps <= 0:
        raise ValueError("target_fps must be greater than zero")
    if source_fps <= 0:
        raise ValueError("source_fps must be greater than zero")
    return max(1, int(round(source_fps / target_fps)))


def sample_video_frames(
    video_path: str | Path,
    *,
    target_fps: float,
    input_width: int,
    input_height: int,
    fallback_fps: float,
) -> SampledVideoBatch:
    import cv2

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Unable to open video for object detection: {video_path}")

    try:
        source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if source_fps <= 0:
            source_fps = fallback_fps
        if source_fps <= 0:
            raise ValueError("Video FPS is unavailable and no fallback FPS was provided")

        sample_interval_frames = compute_sample_interval_frames(source_fps, target_fps)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        sampled_frames: list[SampledVideoFrame] = []
        frame_index = 0

        while True:
            grabbed = capture.grab()
            if not grabbed:
                break

            if frame_index % sample_interval_frames == 0:
                retrieved, frame = capture.retrieve()
                if not retrieved or frame is None:
                    break
                resized = cv2.resize(frame, (input_width, input_height), interpolation=cv2.INTER_LINEAR)
                sampled_frames.append(
                    SampledVideoFrame(
                        frame_seq_no=frame_index,
                        timestamp_sec=frame_index / source_fps,
                        image=resized,
                    )
                )

            frame_index += 1

        if frame_count <= 0:
            frame_count = frame_index
    finally:
        capture.release()

    if not sampled_frames:
        raise ValueError("No sampled frames were available for object detection")

    sampled_fps = source_fps / sample_interval_frames
    return SampledVideoBatch(
        source_fps=source_fps,
        frame_count=frame_count,
        sample_interval_frames=sample_interval_frames,
        sampled_fps=sampled_fps,
        input_width=input_width,
        input_height=input_height,
        frames=sampled_frames,
    )


class Yolo26Detector:
    def __init__(
        self,
        config: Yolo26DetectorConfig,
        *,
        model_loader: Callable[[str], object] | None = None,
    ) -> None:
        self._config = config
        self._model_loader = model_loader or self._default_model_loader
        self._model: object | None = None

    @staticmethod
    def _default_model_loader(model_name: str) -> object:
        from ultralytics import YOLO

        return YOLO(model_name)

    def _resolve_runtime_settings(self) -> tuple[str, bool]:
        import torch

        device = self._config.device.strip()
        if not device:
            raise ValueError("Object detector device must not be empty")

        normalized_device = device.lower()
        if normalized_device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is not available. Set OBJECT_DETECTOR_DEVICE=cpu or run the worker on a GPU host."
            )

        use_fp16 = self._config.use_fp16 and normalized_device.startswith("cuda")
        return device, use_fp16

    def _get_model(self) -> object:
        if self._model is None:
            self._model = self._model_loader(self._config.model_name)
        return self._model

    def load_model(self) -> None:
        self._resolve_runtime_settings()
        self._get_model()

    def detect(self, sampled_video: SampledVideoBatch) -> VideoDetectionBatch:
        import time

        device, use_fp16 = self._resolve_runtime_settings()
        model = self._get_model()
        images = [frame.image for frame in sampled_video.frames]
        if self._config.batch_size <= 0:
            raise ValueError("YOLO batch size must be greater than zero")
        batch_size = min(self._config.batch_size, len(images))

        try:
            import torch

            torch.cuda.synchronize()
        except Exception:  # noqa: BLE001
            torch = None

        inference_start = time.perf_counter()
        results = []
        for start_index in range(0, len(images), batch_size):
            image_batch = images[start_index : start_index + batch_size]
            results.extend(
                list(
                    model.predict(  # type: ignore[call-arg]
                        source=image_batch,
                        conf=self._config.confidence_threshold,
                        imgsz=(self._config.input_height, self._config.input_width),
                        device=device,
                        half=use_fp16,
                        batch=len(image_batch),
                        stream=False,
                        verbose=False,
                    )
                )
            )
        if torch is not None:
            torch.cuda.synchronize()
        inference_sec = time.perf_counter() - inference_start

        postprocess_start = time.perf_counter()
        frames: list[DetectedFrame] = []
        for sampled_frame, result in zip(sampled_video.frames, results, strict=True):
            names = getattr(result, "names", None) or getattr(model, "names", {})
            boxes = getattr(result, "boxes", None)
            detections: list[DetectedBox] = []
            if boxes is not None:
                xyxy_values = boxes.xyxy.tolist()
                confidence_values = boxes.conf.tolist()
                class_values = boxes.cls.tolist()
                for xyxy, confidence, class_id in zip(xyxy_values, confidence_values, class_values, strict=True):
                    if float(confidence) <= self._config.confidence_threshold:
                        continue
                    class_index = int(class_id)
                    if isinstance(names, dict):
                        class_name = str(names.get(class_index, class_index))
                    elif isinstance(names, (list, tuple)) and 0 <= class_index < len(names):
                        class_name = str(names[class_index])
                    else:
                        class_name = str(class_index)
                    detections.append(
                        DetectedBox(
                            class_name=class_name,
                            confidence=float(confidence),
                            x1=float(xyxy[0]),
                            y1=float(xyxy[1]),
                            x2=float(xyxy[2]),
                            y2=float(xyxy[3]),
                        )
                    )

            frames.append(
                DetectedFrame(
                    frame_seq_no=sampled_frame.frame_seq_no,
                    timestamp_sec=sampled_frame.timestamp_sec,
                    detections=detections,
                )
                )

        postprocess_sec = time.perf_counter() - postprocess_start
        return VideoDetectionBatch(
            source_fps=sampled_video.source_fps,
            frame_count=sampled_video.frame_count,
            sample_interval_frames=sampled_video.sample_interval_frames,
            sampled_fps=sampled_video.sampled_fps,
            input_width=sampled_video.input_width,
            input_height=sampled_video.input_height,
            confidence_threshold=self._config.confidence_threshold,
            model_name=self._config.model_name,
            inference_dtype="fp16" if use_fp16 else "fp32",
            frames=frames,
            runtime_sec={
                "inference": round(inference_sec, 3),
                "postprocess": round(postprocess_sec, 3),
            },
        )
