from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

WINDOW_SEC = 8.0
MIN_SERIES_POINTS = 8
MAX_SERIES_POINTS = 288
COSMOS_FRAMES_PER_WINDOW = 8
CHRONOS_MODEL_NAME = "amazon/chronos-2"
COSMOS_MODEL_NAME = "nvidia/Cosmos-Embed1-448p"
CACHE_VERSION = "event-model-embeddings/v2"
CHRONOS_POOLING = "mean_variates_tokens"
CACHE_FILENAME = "event_model_embeddings.json"
FRAME_FALLBACK_OFFSETS = (0, -1, 1, -2, 2, -4, 4, -8, 8, -16, 16, -32, 32)

SEI_FEATURES = (
    "vehicle_speed_mps",
    "accelerator_pedal_position",
    "steering_wheel_angle",
    "blinker_on_left",
    "blinker_on_right",
    "brake_applied",
    "linear_acceleration_mps2_x",
    "linear_acceleration_mps2_y",
    "linear_acceleration_mps2_z",
)


def _event_window(event: dict[str, Any], duration_sec: float) -> tuple[float, float]:
    duration_sec = max(float(duration_sec), 0.25)
    if duration_sec <= WINDOW_SEC:
        return 0.0, duration_sec

    event_start = min(max(float(event.get("start_time_sec", 0.0)), 0.0), duration_sec)
    event_end = min(max(float(event.get("end_time_sec", event_start)), event_start), duration_sec)
    center = (event_start + event_end) / 2.0
    start = min(max(center - (WINDOW_SEC / 2.0), 0.0), max(duration_sec - WINDOW_SEC, 0.0))
    return round(start, 3), round(start + WINDOW_SEC, 3)


def _event_id(event: dict[str, Any]) -> str:
    event_id = event.get("event_id")
    if isinstance(event_id, str) and event_id:
        return event_id
    return f"{event.get('event_type', 'event')}:{event.get('start_time_sec', 0.0)}"


def _numeric(value: Any) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        return float(value)
    return 0.0


def _series_for_window(review_export: dict[str, Any], start: float, end: float) -> np.ndarray | None:
    frames = [
        frame
        for frame in review_export.get("sei_frames", [])
        if isinstance(frame, dict) and start <= float(frame.get("timestamp_sec", 0.0)) <= end
    ]
    if not frames:
        return None

    values = np.asarray(
        [[_numeric(frame.get(feature)) for frame in frames] for feature in SEI_FEATURES],
        dtype=np.float32,
    )
    if values.shape[1] > MAX_SERIES_POINTS:
        indices = np.linspace(0, values.shape[1] - 1, MAX_SERIES_POINTS, dtype=np.int64)
        values = values[:, indices]
    elif values.shape[1] < MIN_SERIES_POINTS:
        pad_count = MIN_SERIES_POINTS - values.shape[1]
        values = np.pad(values, ((0, 0), (0, pad_count)), mode="edge")
    return values


def _load_chronos(device_map: str):
    try:
        import torch
        from chronos import Chronos2Pipeline
    except ImportError as exc:
        raise RuntimeError(
            "Chronos dependencies are missing. Install chronos-forecasting and torch in the environment running this script."
        ) from exc

    pipeline = Chronos2Pipeline.from_pretrained(CHRONOS_MODEL_NAME, device_map=device_map)
    return pipeline, torch


class _ChronosEmbedder:
    def __init__(self, device_map: str) -> None:
        self.device_map = device_map
        self._pipeline: Any | None = None
        self._torch: Any | None = None

    def _ensure_loaded(self) -> tuple[Any, Any]:
        if self._pipeline is None or self._torch is None:
            self._pipeline, self._torch = _load_chronos(self.device_map)
        return self._pipeline, self._torch

    def embed(self, series_list: list[np.ndarray], *, batch_size: int) -> list[list[float]]:
        if not series_list:
            return []

        pipeline, torch = self._ensure_loaded()
        tensors = [torch.from_numpy(series) for series in series_list]
        embeddings, _ = pipeline.embed(tensors, batch_size=batch_size)

        vectors: list[list[float]] = []
        for embedding in embeddings:
            x = embedding.detach().cpu()
            pooled = x.mean(dim=(0, 1))
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=0)
            vectors.append([float(value) for value in pooled.tolist()])
        return vectors


def _load_cosmos(device: str):
    try:
        import decord
        import torch
        from transformers import AutoModel, AutoProcessor
    except ImportError as exc:
        raise RuntimeError(
            "Cosmos dependencies are missing. Install decord, transformers, and torch in the environment running this script."
        ) from exc

    resolved_device = device
    if resolved_device == "auto":
        resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if resolved_device.startswith("cuda") else torch.float32
    model = AutoModel.from_pretrained(COSMOS_MODEL_NAME, trust_remote_code=True).to(resolved_device, dtype=dtype)
    model.eval()
    processor = AutoProcessor.from_pretrained(COSMOS_MODEL_NAME, trust_remote_code=True)
    return decord, torch, model, processor, resolved_device, dtype


class _OpenCvFrameReader:
    def __init__(self, video_path: Path) -> None:
        try:
            import cv2
        except ImportError:
            self._cv2 = None
            self._capture = None
            return

        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            capture.release()
            self._cv2 = None
            self._capture = None
            return

        self._cv2 = cv2
        self._capture = capture

    def read_frame(self, frame_id: int, total_frames: int) -> np.ndarray | None:
        if self._cv2 is None or self._capture is None:
            return None

        for offset in FRAME_FALLBACK_OFFSETS:
            candidate = min(max(frame_id + offset, 0), max(total_frames - 1, 0))
            self._capture.set(self._cv2.CAP_PROP_POS_FRAMES, candidate)
            ok, frame = self._capture.read()
            if ok and frame is not None:
                return self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2RGB)
        return None

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()


def _read_frame_with_opencv(video_path: Path, frame_id: int, total_frames: int) -> np.ndarray | None:
    reader = _OpenCvFrameReader(video_path)
    try:
        return reader.read_frame(frame_id, total_frames)
    finally:
        reader.close()


def _read_frame_with_decord_fallback(reader: Any, frame_id: int, total_frames: int) -> np.ndarray | None:
    for offset in FRAME_FALLBACK_OFFSETS:
        candidate = min(max(frame_id + offset, 0), max(total_frames - 1, 0))
        try:
            return reader[candidate].asnumpy()
        except Exception:  # noqa: BLE001
            pass
        try:
            return reader.get_batch([candidate]).asnumpy()[0]
        except Exception:  # noqa: BLE001
            continue
    return None


def _sample_window_frames(
    reader: Any,
    video_path: Path,
    fps: float,
    total_frames: int,
    start: float,
    end: float,
    *,
    prefer_opencv: bool = False,
    opencv_reader: _OpenCvFrameReader | None = None,
) -> tuple[np.ndarray | None, bool]:
    start_idx = min(max(int(round(start * fps)), 0), max(total_frames - 1, 0))
    end_idx = min(max(int(round(end * fps)), start_idx), max(total_frames - 1, 0))
    frame_ids = np.linspace(start_idx, end_idx, COSMOS_FRAMES_PER_WINDOW, dtype=np.int64).tolist()
    decord_error: Exception | None = None
    if not prefer_opencv:
        try:
            frames = reader.get_batch(frame_ids).asnumpy()
            return np.transpose(frames, (0, 3, 1, 2)), False
        except Exception as exc:  # noqa: BLE001
            decord_error = exc

    recovered_frames: list[np.ndarray] = []
    used_opencv = False
    for frame_id in frame_ids:
        frame = (
            opencv_reader.read_frame(int(frame_id), total_frames)
            if opencv_reader is not None
            else _read_frame_with_opencv(video_path, int(frame_id), total_frames)
        )
        if frame is not None:
            used_opencv = True
        if frame is None and not prefer_opencv:
            frame = _read_frame_with_decord_fallback(reader, int(frame_id), total_frames)
        if frame is None:
            error_text = f": {decord_error}" if decord_error is not None else ""
            print(f"  warning: skipping Cosmos window {start:.3f}-{end:.3f}s; could not decode frame {frame_id}{error_text}")
            return None, used_opencv
        recovered_frames.append(frame)
    frames = np.stack(recovered_frames, axis=0)
    return np.transpose(frames, (0, 3, 1, 2)), used_opencv


class _CosmosEmbedder:
    def __init__(self, device: str) -> None:
        self.device = device
        self._loaded: tuple[Any, Any, Any, Any, str, Any] | None = None

    def _ensure_loaded(self) -> tuple[Any, Any, Any, Any, str, Any]:
        if self._loaded is None:
            self._loaded = _load_cosmos(self.device)
        return self._loaded

    def embed(
        self,
        video_path: Path,
        windows: list[tuple[float, float]],
        *,
        batch_size: int,
    ) -> list[list[float] | None]:
        if not windows or not video_path.exists():
            return [None for _ in windows]

        decord, torch, model, processor, resolved_device, dtype = self._ensure_loaded()
        try:
            reader = decord.VideoReader(str(video_path))
        except Exception as exc:  # noqa: BLE001
            print(f"  warning: skipping Cosmos for {video_path}; video reader failed: {exc}")
            return [None for _ in windows]
        fps = float(reader.get_avg_fps())
        total_frames = len(reader)

        vectors: list[list[float] | None] = []
        opencv_reader = _OpenCvFrameReader(video_path)
        prefer_opencv = False
        try:
            with torch.no_grad():
                for start_index in range(0, len(windows), batch_size):
                    batch_windows = windows[start_index : start_index + batch_size]
                    batch_results: list[list[float] | None] = [None for _ in batch_windows]
                    valid_positions: list[int] = []
                    valid_frame_batches: list[np.ndarray] = []
                    for batch_position, (start, end) in enumerate(batch_windows):
                        frame_batch, used_opencv = _sample_window_frames(
                            reader,
                            video_path,
                            fps,
                            total_frames,
                            start,
                            end,
                            prefer_opencv=prefer_opencv,
                            opencv_reader=opencv_reader,
                        )
                        if used_opencv and not prefer_opencv:
                            prefer_opencv = True
                            print(f"  warning: Decord seek failed for {video_path}; using OpenCV for remaining windows")
                        if frame_batch is None:
                            continue
                        valid_positions.append(batch_position)
                        valid_frame_batches.append(frame_batch)

                    if valid_frame_batches:
                        try:
                            videos = np.stack(valid_frame_batches, axis=0)
                            inputs = processor(videos=videos).to(resolved_device, dtype=dtype)
                            output = model.get_video_embeddings(**inputs)
                            normalized = torch.nn.functional.normalize(output.visual_proj, dim=-1)
                            for batch_position, row in zip(valid_positions, normalized.detach().float().cpu().tolist(), strict=False):
                                batch_results[batch_position] = [float(value) for value in row]
                        except Exception as exc:  # noqa: BLE001
                            print(f"  warning: Cosmos batch embedding failed for {video_path}; retrying windows individually: {exc}")
                            for batch_position, frame_batch in zip(valid_positions, valid_frame_batches, strict=False):
                                try:
                                    videos = np.expand_dims(frame_batch, axis=0)
                                    inputs = processor(videos=videos).to(resolved_device, dtype=dtype)
                                    output = model.get_video_embeddings(**inputs)
                                    normalized = torch.nn.functional.normalize(output.visual_proj, dim=-1)
                                    batch_results[batch_position] = [
                                        float(value)
                                        for value in normalized.detach().float().cpu().tolist()[0]
                                    ]
                                except Exception as window_exc:  # noqa: BLE001
                                    start, end = batch_windows[batch_position]
                                    print(
                                        f"  warning: skipping Cosmos window {start:.3f}-{end:.3f}s "
                                        f"for {video_path}: {window_exc}"
                                    )
                    vectors.extend(batch_results)
        finally:
            opencv_reader.close()
        return vectors


def _video_path_from_export(review_export: dict[str, Any]) -> Path | None:
    video = review_export.get("video") if isinstance(review_export.get("video"), dict) else {}
    metadata = video.get("metadata") if isinstance(video.get("metadata"), dict) else {}
    candidates = [
        metadata.get("local_source_path"),
        video.get("storage_path"),
    ]
    for candidate in candidates:
        if isinstance(candidate, str) and candidate and not candidate.startswith("imported://"):
            path = Path(candidate)
            if path.exists():
                return path
    return None


def _load_review_export(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_cache(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _load_existing_cache_payload(cache_path: Path) -> dict[str, Any]:
    if not cache_path.exists():
        return {}

    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}
    return payload if isinstance(payload, dict) else {}


def _cache_uses_current_chronos(payload: dict[str, Any]) -> bool:
    return payload.get("chronos_model") == CHRONOS_MODEL_NAME and payload.get("chronos_pooling") == CHRONOS_POOLING


def _cache_uses_current_cosmos(payload: dict[str, Any]) -> bool:
    return (
        payload.get("cosmos_model") == COSMOS_MODEL_NAME
        and payload.get("cosmos_frames_per_window") == COSMOS_FRAMES_PER_WINDOW
    )


def _event_payloads_by_id(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    events = payload.get("events")
    if not isinstance(events, list):
        return {}

    by_event_id: dict[str, dict[str, Any]] = {}
    for event_payload in events:
        if not isinstance(event_payload, dict):
            continue
        event_id = event_payload.get("event_id")
        if isinstance(event_id, str) and event_id:
            by_event_id[event_id] = event_payload
    return by_event_id


def _review_paths_for_selection(
    artifacts_dir: Path,
    *,
    video_ids: list[str] | None = None,
    limit: int = 0,
) -> list[Path]:
    review_paths = sorted(artifacts_dir.glob("*/review_export.json"))
    if video_ids:
        selected_video_ids = set(video_ids)
        review_paths = [path for path in review_paths if path.parent.name in selected_video_ids]
    if limit > 0:
        review_paths = review_paths[:limit]
    return review_paths


def _cache_complete_for_review(
    review_export_path: Path,
    cache_path: Path,
    *,
    require_chronos: bool,
    require_cosmos: bool,
    retry_unavailable: bool,
) -> bool:
    if not cache_path.exists():
        return False

    try:
        review_export = _load_review_export(review_export_path)
        cache_payload = _load_existing_cache_payload(cache_path)
    except Exception:  # noqa: BLE001
        return False

    event_ids = [
        _event_id(event)
        for event in review_export.get("events", [])
        if isinstance(event, dict)
    ]
    if not event_ids:
        return True

    if require_chronos and not _cache_uses_current_chronos(cache_payload):
        return False
    if require_cosmos and not _cache_uses_current_cosmos(cache_payload):
        return False

    cached_events = cache_payload.get("events")
    if not isinstance(cached_events, list):
        return False

    by_event_id = {
        event_payload.get("event_id"): event_payload
        for event_payload in cached_events
        if isinstance(event_payload, dict) and isinstance(event_payload.get("event_id"), str)
    }
    for event_id in event_ids:
        event_payload = by_event_id.get(event_id)
        if not isinstance(event_payload, dict):
            return False
        if (
            require_chronos
            and _numeric_vector(event_payload.get("chronos_vector")) is None
            and (retry_unavailable or _unavailable_reason(event_payload.get("chronos_unavailable")) is None)
        ):
            return False
        if (
            require_cosmos
            and _numeric_vector(event_payload.get("cosmos_vector")) is None
            and (retry_unavailable or _unavailable_reason(event_payload.get("cosmos_unavailable")) is None)
        ):
            return False
    return True


def _numeric_vector(raw_vector: object) -> list[float] | None:
    if not isinstance(raw_vector, list) or not raw_vector:
        return None
    vector: list[float] = []
    for value in raw_vector:
        if not isinstance(value, (int, float)):
            return None
        vector.append(float(value))
    return vector


def _unavailable_reason(raw_reason: object) -> str | None:
    if isinstance(raw_reason, str) and raw_reason:
        return raw_reason
    if raw_reason is True:
        return "unavailable"
    return None


def build_cache_for_review(
    review_export_path: Path,
    *,
    chronos_embedder: _ChronosEmbedder | None,
    cosmos_embedder: _CosmosEmbedder | None,
    chronos_batch_size: int,
    cosmos_batch_size: int,
    retry_unavailable: bool = False,
) -> dict[str, Any]:
    review_export = _load_review_export(review_export_path)
    video = review_export.get("video") if isinstance(review_export.get("video"), dict) else {}
    video_id = str(video.get("video_id") or review_export_path.parent.name)
    duration_sec = float(video.get("duration_sec") or 0.0)
    events = [event for event in review_export.get("events", []) if isinstance(event, dict)]
    existing_cache_payload = _load_existing_cache_payload(review_export_path.parent / CACHE_FILENAME)
    existing_events = _event_payloads_by_id(existing_cache_payload)
    reuse_existing_chronos = _cache_uses_current_chronos(existing_cache_payload)
    reuse_existing_cosmos = _cache_uses_current_cosmos(existing_cache_payload)
    existing_chronos_by_window: dict[tuple[float, float], list[float]] = {}
    existing_cosmos_by_window: dict[tuple[float, float], list[float]] = {}
    existing_chronos_unavailable_by_window: dict[tuple[float, float], str] = {}
    existing_cosmos_unavailable_by_window: dict[tuple[float, float], str] = {}
    for existing_event in existing_events.values():
        if not isinstance(existing_event, dict):
            continue
        start = existing_event.get("start_time_sec")
        end = existing_event.get("end_time_sec")
        if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
            continue
        window_key = (round(float(start), 3), round(float(end), 3))
        existing_chronos_vector = _numeric_vector(existing_event.get("chronos_vector")) if reuse_existing_chronos else None
        existing_cosmos_vector = _numeric_vector(existing_event.get("cosmos_vector")) if reuse_existing_cosmos else None
        if existing_chronos_vector is not None:
            existing_chronos_by_window[window_key] = existing_chronos_vector
        elif not retry_unavailable:
            existing_chronos_unavailable = _unavailable_reason(existing_event.get("chronos_unavailable"))
            if existing_chronos_unavailable is not None:
                existing_chronos_unavailable_by_window[window_key] = existing_chronos_unavailable
        if existing_cosmos_vector is not None:
            existing_cosmos_by_window[window_key] = existing_cosmos_vector
        elif not retry_unavailable:
            existing_cosmos_unavailable = _unavailable_reason(existing_event.get("cosmos_unavailable"))
            if existing_cosmos_unavailable is not None:
                existing_cosmos_unavailable_by_window[window_key] = existing_cosmos_unavailable

    event_payloads: list[dict[str, Any]] = []
    cosmos_input_windows: list[tuple[float, float]] = []
    cosmos_pending_indices_by_window: dict[tuple[float, float], list[int]] = {}
    chronos_inputs: list[np.ndarray] = []
    chronos_input_windows: list[tuple[float, float]] = []
    chronos_pending_indices_by_window: dict[tuple[float, float], list[int]] = {}
    for event in events:
        start, end = _event_window(event, duration_sec)
        window_key = (start, end)
        event_id = _event_id(event)
        existing_event = existing_events.get(event_id, {})
        event_payload = {
            "event_id": event_id,
            "event_type": str(event.get("event_type", "baseline_driving")),
            "start_time_sec": start,
            "end_time_sec": end,
        }
        existing_chronos_vector = _numeric_vector(existing_event.get("chronos_vector")) if reuse_existing_chronos else None
        existing_cosmos_vector = _numeric_vector(existing_event.get("cosmos_vector")) if reuse_existing_cosmos else None
        if existing_chronos_vector is not None:
            event_payload["chronos_vector"] = existing_chronos_vector
        elif not retry_unavailable:
            existing_chronos_unavailable = _unavailable_reason(existing_event.get("chronos_unavailable"))
            if existing_chronos_unavailable is not None:
                event_payload["chronos_unavailable"] = existing_chronos_unavailable
        if existing_cosmos_vector is not None:
            event_payload["cosmos_vector"] = existing_cosmos_vector
        elif not retry_unavailable:
            existing_cosmos_unavailable = _unavailable_reason(existing_event.get("cosmos_unavailable"))
            if existing_cosmos_unavailable is not None:
                event_payload["cosmos_unavailable"] = existing_cosmos_unavailable

        event_payloads.append(event_payload)
        event_payload_index = len(event_payloads) - 1
        if (
            "chronos_vector" not in event_payload
            and "chronos_unavailable" not in event_payload
            and window_key in existing_chronos_by_window
        ):
            event_payload["chronos_vector"] = existing_chronos_by_window[window_key]
        elif (
            "chronos_vector" not in event_payload
            and "chronos_unavailable" not in event_payload
            and window_key in existing_chronos_unavailable_by_window
        ):
            event_payload["chronos_unavailable"] = existing_chronos_unavailable_by_window[window_key]
        if (
            "cosmos_vector" not in event_payload
            and "cosmos_unavailable" not in event_payload
            and window_key in existing_cosmos_by_window
        ):
            event_payload["cosmos_vector"] = existing_cosmos_by_window[window_key]
        elif (
            "cosmos_vector" not in event_payload
            and "cosmos_unavailable" not in event_payload
            and window_key in existing_cosmos_unavailable_by_window
        ):
            event_payload["cosmos_unavailable"] = existing_cosmos_unavailable_by_window[window_key]

        if (
            chronos_embedder is not None
            and "chronos_vector" not in event_payload
            and "chronos_unavailable" not in event_payload
        ):
            series = _series_for_window(review_export, start, end)
            if series is not None:
                if window_key not in chronos_pending_indices_by_window:
                    chronos_pending_indices_by_window[window_key] = []
                    chronos_input_windows.append(window_key)
                    chronos_inputs.append(series)
                chronos_pending_indices_by_window[window_key].append(event_payload_index)
            else:
                event_payload["chronos_unavailable"] = "missing_sei_window"
                existing_chronos_unavailable_by_window[window_key] = "missing_sei_window"
        if (
            cosmos_embedder is not None
            and "cosmos_vector" not in event_payload
            and "cosmos_unavailable" not in event_payload
        ):
            if window_key not in cosmos_pending_indices_by_window:
                cosmos_pending_indices_by_window[window_key] = []
                cosmos_input_windows.append(window_key)
            cosmos_pending_indices_by_window[window_key].append(event_payload_index)

    if chronos_embedder is not None and chronos_inputs:
        chronos_vectors = chronos_embedder.embed(chronos_inputs, batch_size=chronos_batch_size)
        for window_key, vector in zip(chronos_input_windows, chronos_vectors, strict=False):
            for event_index in chronos_pending_indices_by_window.get(window_key, []):
                event_payloads[event_index]["chronos_vector"] = vector

    video_path = _video_path_from_export(review_export)
    if cosmos_embedder is not None and video_path is not None and cosmos_input_windows:
        cosmos_vectors = cosmos_embedder.embed(
            video_path,
            cosmos_input_windows,
            batch_size=cosmos_batch_size,
        )
        for window_key, vector in zip(cosmos_input_windows, cosmos_vectors, strict=False):
            if vector is not None:
                for event_index in cosmos_pending_indices_by_window.get(window_key, []):
                    event_payloads[event_index]["cosmos_vector"] = vector
            else:
                for event_index in cosmos_pending_indices_by_window.get(window_key, []):
                    event_payloads[event_index]["cosmos_unavailable"] = "decode_failed"
    elif cosmos_embedder is not None and video_path is None and cosmos_input_windows:
        for window_key in cosmos_input_windows:
            for event_index in cosmos_pending_indices_by_window.get(window_key, []):
                event_payloads[event_index]["cosmos_unavailable"] = "missing_video_source"

    return {
        "version": CACHE_VERSION,
        "video_id": video_id,
        "source_filename": str(video.get("source_filename", "")),
        "window_sec": WINDOW_SEC,
        "chronos_model": CHRONOS_MODEL_NAME,
        "chronos_pooling": CHRONOS_POOLING,
        "cosmos_model": COSMOS_MODEL_NAME,
        "cosmos_frames_per_window": COSMOS_FRAMES_PER_WINDOW,
        "events": event_payloads,
    }


def build_caches(
    *,
    artifacts_dir: Path,
    video_ids: list[str] | None = None,
    limit: int = 0,
    chronos_device_map: str = "cuda",
    cosmos_device: str = "auto",
    chronos_batch_size: int = 64,
    cosmos_batch_size: int = 4,
    skip_chronos: bool = False,
    skip_cosmos: bool = False,
    skip_existing: bool = False,
    retry_unavailable: bool = False,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    review_paths = _review_paths_for_selection(artifacts_dir, video_ids=video_ids, limit=limit)
    if not review_paths:
        raise FileNotFoundError(f"No review_export.json files found under {artifacts_dir}")

    chronos_embedder = None if skip_chronos else _ChronosEmbedder(chronos_device_map)
    cosmos_embedder = None if skip_cosmos else _CosmosEmbedder(cosmos_device)

    processed_videos = 0
    skipped_videos = 0
    failed_videos = 0
    failed_video_ids: list[str] = []
    chronos_event_windows = 0
    cosmos_event_windows = 0
    total_event_windows = 0
    for index, review_export_path in enumerate(review_paths, start=1):
        cache_path = review_export_path.parent / CACHE_FILENAME
        video_id = review_export_path.parent.name
        if skip_existing and _cache_complete_for_review(
            review_export_path,
            cache_path,
            require_chronos=not skip_chronos,
            require_cosmos=not skip_cosmos,
            retry_unavailable=retry_unavailable,
        ):
            skipped_videos += 1
            if progress_callback is not None:
                progress_callback(
                    {
                        "index": index,
                        "total_videos": len(review_paths),
                        "processed_videos": processed_videos,
                        "skipped_videos": skipped_videos,
                        "current_video_id": video_id,
                        "message": f"Already cached {video_id}",
                    }
                )
            print(f"[{index}/{len(review_paths)}] {video_id} | already cached")
            continue

        if progress_callback is not None:
            progress_callback(
                {
                    "index": index,
                    "total_videos": len(review_paths),
                    "processed_videos": processed_videos,
                    "skipped_videos": skipped_videos,
                    "current_video_id": video_id,
                    "message": f"Embedding {video_id}",
                }
            )
        print(f"[{index}/{len(review_paths)}] {video_id}")
        try:
            payload = build_cache_for_review(
                review_export_path,
                chronos_embedder=chronos_embedder,
                cosmos_embedder=cosmos_embedder,
                chronos_batch_size=chronos_batch_size,
                cosmos_batch_size=cosmos_batch_size,
                retry_unavailable=retry_unavailable,
            )
        except Exception as exc:  # noqa: BLE001
            failed_videos += 1
            failed_video_ids.append(video_id)
            print(f"  warning: failed to build event embeddings for {video_id}: {exc}")
            if progress_callback is not None:
                progress_callback(
                    {
                        "index": index,
                        "total_videos": len(review_paths),
                        "processed_videos": processed_videos,
                        "skipped_videos": skipped_videos,
                        "failed_videos": failed_videos,
                        "failed_video_ids": failed_video_ids[-20:],
                        "current_video_id": video_id,
                        "message": f"Failed {video_id}: {exc}",
                    }
                )
            continue
        _write_cache(cache_path, payload)
        processed_videos += 1
        event_count = len(payload["events"])
        chronos_count = sum(1 for event in payload["events"] if "chronos_vector" in event)
        cosmos_count = sum(1 for event in payload["events"] if "cosmos_vector" in event)
        total_event_windows += event_count
        chronos_event_windows += chronos_count
        cosmos_event_windows += cosmos_count
        print(f"  wrote {cache_path} | chronos={chronos_count} cosmos={cosmos_count}")
        if progress_callback is not None:
            progress_callback(
                {
                    "index": index,
                    "total_videos": len(review_paths),
                    "processed_videos": processed_videos,
                    "skipped_videos": skipped_videos,
                    "failed_videos": failed_videos,
                    "failed_video_ids": failed_video_ids[-20:],
                    "current_video_id": video_id,
                    "total_event_windows": total_event_windows,
                    "chronos_event_windows": chronos_event_windows,
                    "cosmos_event_windows": cosmos_event_windows,
                    "message": f"Cached {video_id} | chronos={chronos_count} cosmos={cosmos_count}",
                }
            )

    return {
        "total_videos": len(review_paths),
        "processed_videos": processed_videos,
        "skipped_videos": skipped_videos,
        "failed_videos": failed_videos,
        "failed_video_ids": failed_video_ids[-20:],
        "total_event_windows": total_event_windows,
        "chronos_event_windows": chronos_event_windows,
        "cosmos_event_windows": cosmos_event_windows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Chronos and Cosmos event-window embedding caches.")
    parser.add_argument("--artifacts-dir", default="data/artifacts", help="Artifacts directory containing */review_export.json")
    parser.add_argument("--video-id", action="append", default=[], help="Only process this video id; can be repeated")
    parser.add_argument("--limit", type=int, default=0, help="Maximum videos to process; 0 means all")
    parser.add_argument("--chronos-device-map", default="cuda", help="Chronos device_map value")
    parser.add_argument("--cosmos-device", default="auto", help="Cosmos device: auto, cuda, cuda:0, or cpu")
    parser.add_argument("--chronos-batch-size", type=int, default=64)
    parser.add_argument("--cosmos-batch-size", type=int, default=4)
    parser.add_argument("--skip-chronos", action="store_true")
    parser.add_argument("--skip-cosmos", action="store_true")
    parser.add_argument("--skip-existing", action="store_true", help="Do not rewrite videos that already have a cache file")
    parser.add_argument("--retry-unavailable", action="store_true", help="Retry windows previously marked unavailable")
    args = parser.parse_args()

    build_caches(
        artifacts_dir=Path(args.artifacts_dir),
        video_ids=args.video_id or None,
        limit=args.limit,
        chronos_device_map=args.chronos_device_map,
        cosmos_device=args.cosmos_device,
        chronos_batch_size=args.chronos_batch_size,
        cosmos_batch_size=args.cosmos_batch_size,
        skip_chronos=args.skip_chronos,
        skip_cosmos=args.skip_cosmos,
        skip_existing=args.skip_existing,
        retry_unavailable=args.retry_unavailable,
    )


if __name__ == "__main__":
    main()
