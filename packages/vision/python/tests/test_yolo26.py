import sys
from types import SimpleNamespace

import numpy as np

from shared_vision import (
    SampledVideoBatch,
    SampledVideoFrame,
    Yolo26Detector,
    Yolo26DetectorConfig,
    compute_sample_interval_frames,
)


def test_compute_sample_interval_rounds_to_target_two_fps() -> None:
    assert compute_sample_interval_frames(36.01, 2.0) == 18
    assert compute_sample_interval_frames(24.0, 2.0) == 12


def test_compute_sample_interval_has_minimum_of_one() -> None:
    assert compute_sample_interval_frames(1.5, 2.0) == 1


class _FakeTensor:
    def __init__(self, values: list[object]) -> None:
        self._values = values

    def tolist(self) -> list[object]:
        return self._values


class _FakeBoxes:
    def __init__(self) -> None:
        self.xyxy = _FakeTensor([[10.0, 20.0, 110.0, 220.0]])
        self.conf = _FakeTensor([0.9])
        self.cls = _FakeTensor([0.0])


class _FakeResult:
    def __init__(self) -> None:
        self.names = {0: "car"}
        self.boxes = _FakeBoxes()


class _FakeModel:
    def __init__(self) -> None:
        self.names = {0: "car"}
        self.predict_calls: list[dict[str, object]] = []

    def predict(self, **kwargs: object) -> list[_FakeResult]:
        self.predict_calls.append(kwargs)
        source = kwargs.get("source")
        source_count = len(source) if isinstance(source, list) else 1
        return [_FakeResult() for _ in range(source_count)]


def test_detector_passes_list_of_frames_to_ultralytics(monkeypatch) -> None:
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            synchronize=lambda: None,
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    fake_model = _FakeModel()
    detector = Yolo26Detector(
        Yolo26DetectorConfig(),
        model_loader=lambda _: fake_model,
    )
    sampled_video = SampledVideoBatch(
        source_fps=36.01,
        frame_count=2070,
        sample_interval_frames=18,
        sampled_fps=36.01 / 18,
        input_width=640,
        input_height=480,
        frames=[
            SampledVideoFrame(0, 0.0, np.zeros((480, 640, 3), dtype=np.uint8)),
            SampledVideoFrame(18, 0.5, np.ones((480, 640, 3), dtype=np.uint8)),
        ],
    )

    batch = detector.detect(sampled_video)

    assert len(fake_model.predict_calls) == 1
    source = fake_model.predict_calls[0]["source"]
    assert isinstance(source, list)
    assert len(source) == 2
    assert not isinstance(source, np.ndarray)
    assert source[0] is sampled_video.frames[0].image
    assert fake_model.predict_calls[0]["batch"] == 2
    assert batch.frames[0].detections[0].class_name == "car"


def test_detector_chunks_frames_by_configured_batch_size(monkeypatch) -> None:
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            synchronize=lambda: None,
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    fake_model = _FakeModel()
    detector = Yolo26Detector(
        Yolo26DetectorConfig(batch_size=2),
        model_loader=lambda _: fake_model,
    )
    sampled_video = SampledVideoBatch(
        source_fps=10.0,
        frame_count=50,
        sample_interval_frames=10,
        sampled_fps=1.0,
        input_width=640,
        input_height=480,
        frames=[
            SampledVideoFrame(index * 10, float(index), np.zeros((480, 640, 3), dtype=np.uint8))
            for index in range(5)
        ],
    )

    batch = detector.detect(sampled_video)

    assert [call["batch"] for call in fake_model.predict_calls] == [2, 2, 1]
    assert [len(call["source"]) for call in fake_model.predict_calls] == [2, 2, 1]
    assert len(batch.frames) == 5


def test_detector_allows_cpu_and_disables_fp16(monkeypatch) -> None:
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: False,
            synchronize=lambda: None,
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    fake_model = _FakeModel()
    detector = Yolo26Detector(
        Yolo26DetectorConfig(device="cpu", use_fp16=True),
        model_loader=lambda _: fake_model,
    )
    sampled_video = SampledVideoBatch(
        source_fps=24.0,
        frame_count=240,
        sample_interval_frames=12,
        sampled_fps=2.0,
        input_width=640,
        input_height=480,
        frames=[
            SampledVideoFrame(0, 0.0, np.zeros((480, 640, 3), dtype=np.uint8)),
        ],
    )

    batch = detector.detect(sampled_video)

    assert fake_model.predict_calls[0]["device"] == "cpu"
    assert fake_model.predict_calls[0]["half"] is False
    assert batch.inference_dtype == "fp32"
