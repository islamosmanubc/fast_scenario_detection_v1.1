"""Drop-in runtime package for Tesla SEI extraction and maneuver labeling."""

from .labeling import (
    ScenarioLabeler,
    ScenarioThresholds,
    Telemetry,
    labels_to_str,
    majority_filter_bool,
    true_segments,
    unwrap_heading_deg,
)

# Optional imports: these depend on protobuf runtime.
_optional_exports = {}
try:
    from .mp4_sei import check_video_has_sei, extract_sei_from_video

    _optional_exports.update(
        {
            "check_video_has_sei": check_video_has_sei,
            "extract_sei_from_video": extract_sei_from_video,
        }
    )
except Exception:
    pass

try:
    from .pipeline import (
        SeiArtifacts,
        extract_sei_csv,
        label_events_from_csv,
        run_full_pipeline,
        save_sei_rows_to_csv,
    )

    _optional_exports.update(
        {
            "save_sei_rows_to_csv": save_sei_rows_to_csv,
            "extract_sei_csv": extract_sei_csv,
            "label_events_from_csv": label_events_from_csv,
            "SeiArtifacts": SeiArtifacts,
            "run_full_pipeline": run_full_pipeline,
        }
    )
except Exception:
    pass

__all__ = [
    "Telemetry",
    "ScenarioThresholds",
    "ScenarioLabeler",
    "unwrap_heading_deg",
    "majority_filter_bool",
    "true_segments",
    "labels_to_str",
]

__all__.extend(_optional_exports.keys())
