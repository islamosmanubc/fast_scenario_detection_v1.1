"""Add speed-limit enrichment field to SEI frames

Revision ID: 20260325_0002
Revises: 20260323_0001
Create Date: 2026-03-25 00:00:00
"""

from alembic import op
import sqlalchemy as sa


revision = "20260325_0002"
down_revision = "20260323_0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing = {column["name"] for column in inspector.get_columns("sei_frames")}
    if "speed_limit_mps" not in existing:
        op.add_column("sei_frames", sa.Column("speed_limit_mps", sa.Float(), nullable=True))


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing = {column["name"] for column in inspector.get_columns("sei_frames")}
    if "speed_limit_mps" in existing:
        op.drop_column("sei_frames", "speed_limit_mps")
