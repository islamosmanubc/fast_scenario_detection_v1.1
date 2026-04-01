"""Add processing progress percentage to jobs

Revision ID: 20260326_0003
Revises: 20260325_0002
Create Date: 2026-03-26 00:00:00
"""

from alembic import op
import sqlalchemy as sa


revision = "20260326_0003"
down_revision = "20260325_0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    tables = set(inspector.get_table_names())
    if "jobs" not in tables:
        return
    existing = {column["name"] for column in inspector.get_columns("jobs")}
    if "progress_pct" not in existing:
        op.add_column("jobs", sa.Column("progress_pct", sa.Float(), nullable=True))


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    tables = set(inspector.get_table_names())
    if "jobs" not in tables:
        return
    existing = {column["name"] for column in inspector.get_columns("jobs")}
    if "progress_pct" in existing:
        op.drop_column("jobs", "progress_pct")
