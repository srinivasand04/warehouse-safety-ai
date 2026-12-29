"""incidents: who was told about a critical alert, and who answered

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-24
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

JSON = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")


def upgrade() -> None:
    op.create_table(
        "incidents",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("key", sa.String(length=400), nullable=False),
        sa.Column("alert_id", sa.String(length=200), nullable=False),
        sa.Column("camera_id", sa.String(length=100), nullable=False),
        sa.Column("run_id", sa.String(length=100), nullable=False),
        sa.Column("kind", sa.String(length=20), nullable=False),
        sa.Column("source", sa.String(length=20), nullable=False),
        sa.Column("track_ids", JSON, nullable=False),
        sa.Column("zone", sa.String(length=100), nullable=True),
        sa.Column("min_ttc_s", sa.Float(), nullable=True),
        sa.Column("location_x_m", sa.Float(), nullable=True),
        sa.Column("location_y_m", sa.Float(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("channel", sa.String(length=20), nullable=False),
        sa.Column("messages", JSON, nullable=False),
        sa.Column("supervisor_sent_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("manager_sent_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("error", sa.String(length=300), nullable=True),
        sa.Column("acked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("acked_by", sa.String(length=100), nullable=True),
        sa.Column("ack_shown", sa.Boolean(), nullable=False),
    )
    op.create_index("ix_incidents_created_at", "incidents", ["created_at"])
    op.create_index("ix_incidents_key", "incidents", ["key"])


def downgrade() -> None:
    op.drop_index("ix_incidents_key", table_name="incidents")
    op.drop_index("ix_incidents_created_at", table_name="incidents")
    op.drop_table("incidents")
