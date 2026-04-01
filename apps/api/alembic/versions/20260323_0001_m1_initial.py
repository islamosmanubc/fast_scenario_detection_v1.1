"""Milestone 1 initial schema

Revision ID: 20260323_0001
Revises:
Create Date: 2026-03-23 00:00:00
"""

from alembic import op
import sqlalchemy as sa


revision = "20260323_0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "videos",
        sa.Column("video_id", sa.String(length=36), primary_key=True),
        sa.Column("source_filename", sa.String(length=512), nullable=False),
        sa.Column("storage_path", sa.String(length=1024), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("duration_sec", sa.Float(), nullable=False, server_default="0"),
        sa.Column("fps", sa.Float(), nullable=False, server_default="0"),
        sa.Column("has_embedded_sei", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("all_tags", sa.JSON(), nullable=False),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.Column("processing_version", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "jobs",
        sa.Column("job_id", sa.String(length=36), primary_key=True),
        sa.Column("video_id", sa.String(length=36), sa.ForeignKey("videos.video_id", ondelete="CASCADE")),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_jobs_video_id", "jobs", ["video_id"])

    op.create_table(
        "events",
        sa.Column("event_id", sa.String(length=36), primary_key=True),
        sa.Column("video_id", sa.String(length=36), sa.ForeignKey("videos.video_id", ondelete="CASCADE")),
        sa.Column("event_type", sa.String(length=128), nullable=False),
        sa.Column("start_frame", sa.Integer(), nullable=False),
        sa.Column("end_frame", sa.Integer(), nullable=False),
        sa.Column("start_time_sec", sa.Float(), nullable=False),
        sa.Column("end_time_sec", sa.Float(), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("severity", sa.String(length=16), nullable=False),
        sa.Column("tags", sa.JSON(), nullable=False),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("numeric_evidence", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_events_video_id", "events", ["video_id"])
    op.create_index("ix_events_event_type", "events", ["event_type"])

    op.create_table(
        "sei_frames",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("video_id", sa.String(length=36), sa.ForeignKey("videos.video_id", ondelete="CASCADE")),
        sa.Column("frame_seq_no", sa.Integer(), nullable=False),
        sa.Column("timestamp_sec", sa.Float(), nullable=False),
        sa.Column("vehicle_speed_mps", sa.Float(), nullable=False),
        sa.Column("steering_wheel_angle", sa.Float(), nullable=False),
        sa.Column("linear_acceleration_mps2_x", sa.Float(), nullable=False),
        sa.Column("linear_acceleration_mps2_y", sa.Float(), nullable=False),
        sa.Column("linear_acceleration_mps2_z", sa.Float(), nullable=False),
        sa.Column("brake_applied", sa.Boolean(), nullable=False),
        sa.Column("accelerator_pedal_position", sa.Float(), nullable=False),
        sa.Column("blinker_on_left", sa.Boolean(), nullable=False),
        sa.Column("blinker_on_right", sa.Boolean(), nullable=False),
        sa.Column("gear_state", sa.String(length=32), nullable=False),
        sa.Column("heading_deg", sa.Float(), nullable=False),
        sa.Column("autopilot_state", sa.String(length=32), nullable=False),
        sa.Column("latitude_deg", sa.Float(), nullable=True),
        sa.Column("longitude_deg", sa.Float(), nullable=True),
        sa.Column("raw_payload", sa.JSON(), nullable=False),
    )
    op.create_index("ix_sei_frames_video_id", "sei_frames", ["video_id"])


def downgrade() -> None:
    op.drop_index("ix_sei_frames_video_id", table_name="sei_frames")
    op.drop_table("sei_frames")

    op.drop_index("ix_events_event_type", table_name="events")
    op.drop_index("ix_events_video_id", table_name="events")
    op.drop_table("events")

    op.drop_index("ix_jobs_video_id", table_name="jobs")
    op.drop_table("jobs")

    op.drop_table("videos")
