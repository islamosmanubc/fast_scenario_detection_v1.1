"""Add processing sessions for folder uploads

Revision ID: 20260405_0005
Revises: 20260329_0004
Create Date: 2026-04-05 00:00:00
"""

from alembic import op
import sqlalchemy as sa


revision = "20260405_0005"
down_revision = "20260329_0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "processing_sessions",
        sa.Column("session_id", sa.String(length=36), primary_key=True),
        sa.Column("source_type", sa.String(length=32), nullable=False),
        sa.Column("display_name", sa.String(length=512), nullable=False),
        sa.Column("total_items", sa.Integer(), nullable=False),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.add_column("videos", sa.Column("session_id", sa.String(length=36), nullable=True))
    op.add_column("jobs", sa.Column("session_id", sa.String(length=36), nullable=True))
    op.create_index("ix_videos_session_id", "videos", ["session_id"])
    op.create_index("ix_jobs_session_id", "jobs", ["session_id"])
    op.create_foreign_key(
        "fk_videos_session_id_processing_sessions",
        "videos",
        "processing_sessions",
        ["session_id"],
        ["session_id"],
        ondelete="SET NULL",
    )
    op.create_foreign_key(
        "fk_jobs_session_id_processing_sessions",
        "jobs",
        "processing_sessions",
        ["session_id"],
        ["session_id"],
        ondelete="SET NULL",
    )


def downgrade() -> None:
    op.drop_constraint("fk_jobs_session_id_processing_sessions", "jobs", type_="foreignkey")
    op.drop_constraint("fk_videos_session_id_processing_sessions", "videos", type_="foreignkey")
    op.drop_index("ix_jobs_session_id", table_name="jobs")
    op.drop_index("ix_videos_session_id", table_name="videos")
    op.drop_column("jobs", "session_id")
    op.drop_column("videos", "session_id")
    op.drop_table("processing_sessions")
