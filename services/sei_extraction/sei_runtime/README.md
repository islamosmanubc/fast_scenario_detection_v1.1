# `sei_runtime` Drop-In Package

Self-contained package to reuse SEI extraction + maneuver labeling in another app.

## Exact Files
- `sei_runtime/__init__.py`
- `sei_runtime/labeling.py`
- `sei_runtime/mp4_sei.py`
- `sei_runtime/pipeline.py`
- `sei_runtime/dashcam.proto`
- `tests/test_sei_runtime_labeling.py`

## Core Public Signatures
- `extract_sei_from_video(video_path, dashcam_pb2_module=None) -> list[dict]`
- `check_video_has_sei(video_path, dashcam_pb2_module=None) -> bool`
- `save_sei_rows_to_csv(rows, csv_path) -> Path`
- `extract_sei_csv(video_path, out_dir, filename_prefix="sei_data", dashcam_pb2_module=None) -> Path`
- `label_events_from_csv(sei_csv, fps=12.0, csv_fps=36.0, smooth_win=9, min_seg_s=0.5, lc_turn_gap_s=1.0, labeler=None) -> (frame_df, events_df)`
- `run_full_pipeline(video_path, out_dir, fps=12.0, csv_fps=36.0, dashcam_pb2_module=None) -> SeiArtifacts`
- `ScenarioLabeler(fps, thresholds=None)`
- `ScenarioLabeler.update_buffers(tel: Telemetry) -> None`
- `ScenarioLabeler.assign_labels(tel: Telemetry) -> list[str]`

## Required Imports/Deps
- `numpy`, `pandas`
- `google.protobuf` (for protobuf decode + `MessageToDict`)
- Optional for overlays/legacy flow: `opencv-python` (not required by this package itself)

## Protobuf Requirement
`mp4_sei.py` expects a module containing `SeiMetadata` protobuf:
- preferred: `sei_runtime/dashcam_pb2.py` (generate from `dashcam.proto`)
- supported fallback (in this repo): `global_occupancy_grid.sei_data.src.dashcam_pb2`

`mp4_sei.py` also sets:
- `PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python`

## Minimal Usage
```python
from sei_runtime import run_full_pipeline

artifacts = run_full_pipeline(
    video_path="path/to/front.mp4",
    out_dir="path/to/sei_out",
    fps=12.0,      # target app frame rate
    csv_fps=36.0,  # source SEI sampling rate
)
print(artifacts.sei_csv)
print(artifacts.frame_labels_csv)
print(artifacts.events_csv)
```

## Behavior Notes
- Turn detection: yaw+steer hysteresis (enter/exit thresholds + dwell time)
- Lane change: blinker-driven and disabled while in turn state
- Curved road: sustained steering + blinkers off
- Events: smoothed with majority filter, segmented by min duration, lane-change segments near turns are suppressed

