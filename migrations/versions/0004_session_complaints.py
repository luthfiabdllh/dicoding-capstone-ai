"""Jumlah keluhan yang sudah diteruskan per sesi (rencana-intent.md Fase B).

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-01
"""

import sqlalchemy as sa
from alembic import op

revision = '0004'
down_revision = '0003'
branch_labels = None
depends_on = None

SCHEMA = 'chatbot'


def upgrade() -> None:
    # Batas tool `laporkan_keluhan` per sesi; isi keluhan disimpan di Nest, bukan di sini.
    op.add_column(
        'sessions',
        sa.Column('complaints_reported', sa.Integer(), nullable=False, server_default='0'),
        schema=SCHEMA,
    )


def downgrade() -> None:
    op.drop_column('sessions', 'complaints_reported', schema=SCHEMA)
