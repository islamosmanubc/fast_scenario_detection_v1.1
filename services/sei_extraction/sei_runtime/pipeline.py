"""High-level pipeline: MP4 -> SEI CSV -> frame labels/events."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from .labeling import (
    ScenarioLabeler,
    Telemetry,
    labels_to_str,
    majority_filter_bool,
    true_segments,
    unwrap_heading_deg,
)
from .mp4_sei import check_video_has_sei, extract_sei_from_video


REQUIRED_NUMERIC_COLUMNS = [
    "vehicle_speed_mps",
    "steering_wheel_angle",
    "linear_acceleration_mps2_x",
    "linear_acceleration_mps2_y",
    "heading_deg",
]
OPTIONAL_BOOL_COLUMNS = ["brake_applied", "blinker_on_left", "blinker_on_right"]


@dataclass(frozen=True)
class SeiArtifacts:
    """Artifacts produced by the full runtime pipeline."""

    sei_csv: Path
    frame_labels_csv: Path
    events_csv: Path


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _flatten_row(row: dict[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in row.items():
        if isinstance(value, dict):
            for sub_key, sub_value in value.items():
                flat[f"{key}_{sub_key}"] = sub_value
        elif isinstance(value, (list, dict)):
            flat[key] = str(value)
        else:
            flat[key] = value
    return flat


def save_sei_rows_to_csv(rows: list[dict[str, Any]], csv_path: str | Path) -> Path:
    """Write extracted SEI dict rows to CSV."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        raise ValueError("No SEI rows to write")

    flat_rows = [_flatten_row(r) for r in rows]
    fieldnames: set[str] = set()
    for row in flat_rows:
        fieldnames.update(row.keys())

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sorted(fieldnames))
        writer.writeheader()
        writer.writerows(flat_rows)
    return csv_path


def extract_sei_csv(
    video_path: str | Path,
    out_dir: str | Path,
    filename_prefix: str = "sei_data",
    dashcam_pb2_module: Any | None = None,
) -> Path:
    """Extract SEI metadata from MP4 and save as CSV."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = extract_sei_from_video(video_path, dashcam_pb2_module=dashcam_pb2_module)
    if not rows:
        raise ValueError("No SEI metadata extracted from video")
    out_csv = out_dir / f"{filename_prefix}_{_timestamp()}.csv"
    return save_sei_rows_to_csv(rows, out_csv)


def _prepare_df(df: pd.DataFrame, fps: float, csv_fps: Optional[float]) -> pd.DataFrame:
    if fps <= 0:
        raise ValueError("fps must be > 0")

    if csv_fps is not None and csv_fps > 0:
        step = max(1, int(round(csv_fps / fps)))
        if step > 1:
            df = df.iloc[::step].reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    for col in REQUIRED_NUMERIC_COLUMNS:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in OPTIONAL_BOOL_COLUMNS:
        if col in df.columns:
            df[col] = df[col].fillna(False).astype(bool)
        else:
            df[col] = False

    df["frame0"] = np.arange(len(df), dtype=int)
    df["t_sec"] = df["frame0"] / float(fps)
    heading = unwrap_heading_deg(df["heading_deg"].ffill().fillna(0.0).to_numpy())
    df["heading_unwrap_deg"] = heading
    df["yaw_rate_deg_s"] = np.gradient(heading.astype(np.float64)) * float(fps)
    return df


def label_events_from_csv(
    sei_csv: str | Path,
    fps: float = 12.0,
    csv_fps: Optional[float] = 36.0,
    smooth_win: int = 9,
    min_seg_s: float = 0.5,
    lc_turn_gap_s: float = 1.0,
    labeler: Optional[ScenarioLabeler] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Label maneuvers from SEI CSV.

    Returns:
    - frame_df: original/semi-normalized per-frame table + label_raw + label
    - events_df: segmented event table
    """
    sei_csv = Path(sei_csv)
    df = pd.read_csv(sei_csv)
    df = _prepare_df(df, fps=fps, csv_fps=csv_fps)

    labeler = labeler or ScenarioLabeler(fps=fps)
    labels_raw: list[list[str]] = []

    for i in range(len(df)):
        row = df.iloc[i]
        tel = Telemetry(
            t=float(row["t_sec"]),
            speed_mps=float(row["vehicle_speed_mps"]) if not pd.isna(row["vehicle_speed_mps"]) else 0.0,
            steer_deg=float(row["steering_wheel_angle"]) if not pd.isna(row["steering_wheel_angle"]) else 0.0,
            ax=float(row["linear_acceleration_mps2_x"]) if not pd.isna(row["linear_acceleration_mps2_x"]) else 0.0,
            ay=float(row["linear_acceleration_mps2_y"]) if not pd.isna(row["linear_acceleration_mps2_y"]) else 0.0,
            heading_unwrap_deg=float(row["heading_unwrap_deg"]),
            yaw_rate_deg_s=float(row["yaw_rate_deg_s"]),
            brake=bool(row["brake_applied"]),
            bl_left=bool(row["blinker_on_left"]),
            bl_right=bool(row["blinker_on_right"]),
        )
        labeler.update_buffers(tel)
        labels_raw.append(labeler.assign_labels(tel))

    all_labels = sorted({lab for frame_labs in labels_raw for lab in frame_labs})
    smoothed_presence: dict[str, list[bool]] = {}
    for lab in all_labels:
        presence = [lab in frame_labs for frame_labs in labels_raw]
        smoothed_presence[lab] = majority_filter_bool(presence, win=smooth_win)

    labels_smoothed: list[list[str]] = []
    for i in range(len(labels_raw)):
        labels_smoothed.append([lab for lab in all_labels if smoothed_presence[lab][i]])

    min_seg_frames = max(1, int(round(min_seg_s * float(fps))))
    labels_for_events = [labs if labs else ["normal"] for labs in labels_smoothed]
    unique_event_labels = sorted({lab for frame_labs in labels_for_events for lab in frame_labs})

    events: list[dict[str, Any]] = []
    for lab in unique_event_labels:
        presence = [lab in frame_labs for frame_labs in labels_for_events]
        for s, e in true_segments(presence, min_len=min_seg_frames):
            events.append(
                {
                    "label": lab,
                    "start_frame": int(s),
                    "end_frame": int(e),
                    "start_t": float(s / float(fps)),
                    "end_t": float(e / float(fps)),
                    "duration_s": float((e - s + 1) / float(fps)),
                }
            )

    events.sort(key=lambda x: x["start_t"])
    turn_starts = [e["start_t"] for e in events if e["label"] in ("left_turn", "right_turn")]
    lc_labels = ("lane_change_left", "lane_change_right")
    filtered_events: list[dict[str, Any]] = []
    for e in events:
        if e["label"] in lc_labels:
            if any(0.0 <= (turn_start - e["end_t"]) <= lc_turn_gap_s for turn_start in turn_starts):
                continue
        filtered_events.append(e)

    filtered_labels: list[list[str]] = [[] for _ in range(len(labels_smoothed))]
    for e in filtered_events:
        for i in range(e["start_frame"], e["end_frame"] + 1):
            filtered_labels[i].append(str(e["label"]))

    frame_df = df.copy()
    frame_df["label_raw"] = [labels_to_str(labs) for labs in labels_raw]
    frame_df["label"] = [labels_to_str(labs) for labs in filtered_labels]

    events_df = pd.DataFrame(
        filtered_events,
        columns=["label", "start_frame", "end_frame", "start_t", "end_t", "duration_s"],
    )
    return frame_df, events_df


def run_full_pipeline(
    video_path: str | Path,
    out_dir: str | Path,
    fps: float = 12.0,
    csv_fps: Optional[float] = 36.0,
    dashcam_pb2_module: Any | None = None,
) -> SeiArtifacts:
    """
    Full drop-in pipeline.

    - Validate SEI presence in MP4
    - Extract SEI rows and save sei_data_*.csv
    - Produce frame_labels.csv and events.csv
    """
    video_path = Path(video_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not check_video_has_sei(video_path, dashcam_pb2_module=dashcam_pb2_module):
        raise ValueError(f"No SEI messages found in video: {video_path}")

    sei_csv = extract_sei_csv(
        video_path=video_path,
        out_dir=out_dir,
        filename_prefix="sei_data",
        dashcam_pb2_module=dashcam_pb2_module,
    )
    frame_df, events_df = label_events_from_csv(sei_csv, fps=fps, csv_fps=csv_fps)

    frame_labels_csv = out_dir / "frame_labels.csv"
    events_csv = out_dir / "events.csv"
    frame_df.to_csv(frame_labels_csv, index=False)
    events_df.to_csv(events_csv, index=False)

    return SeiArtifacts(
        sei_csv=sei_csv,
        frame_labels_csv=frame_labels_csv,
        events_csv=events_csv,
    )

