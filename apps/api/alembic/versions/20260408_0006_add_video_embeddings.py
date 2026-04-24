"""Add video embeddings for retrieval visualization

Revision ID: 20260408_0006
Revises: 20260405_0005
Create Date: 2026-04-08 00:00:00
"""

from alembic import op
import sqlalchemy as sa


revision = "20260408_0006"
down_revision = "20260405_0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    table_names = set(inspector.get_table_names())
    existing_indexes = {index["name"] for index in inspector.get_indexes("video_embeddings")} if "video_embeddings" in table_names else set()

    if "video_embeddings" not in table_names:
        op.create_table(
            "video_embeddings",
            sa.Column("video_id", sa.String(length=36), nullable=False),
            sa.Column("embedding_version", sa.String(length=64), nullable=False),
            sa.Column("vector_json", sa.JSON(), nullable=False),
            sa.Column("normalized_vector_json", sa.JSON(), nullable=False),
            sa.Column("dominant_event_types", sa.JSON(), nullable=False),
            sa.Column("projection_x", sa.Float(), nullable=True),
            sa.Column("projection_y", sa.Float(), nullable=True),
            sa.Column("metadata_json", sa.JSON(), nullable=False),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
            sa.ForeignKeyConstraint(["video_id"], ["videos.video_id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("video_id"),
        )

    if "ix_video_embeddings_embedding_version" not in existing_indexes:
        op.create_index("ix_video_embeddings_embedding_version", "video_embeddings", ["embedding_version"])


def downgrade() -> None:
    op.drop_index("ix_video_embeddings_embedding_version", table_name="video_embeddings")
    op.drop_table("video_embeddings")
