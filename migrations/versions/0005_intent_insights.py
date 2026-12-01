"""Label kedua, topik info restoran, dan tanda pertanyaan tak terjawab (rencana-intent.md).

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-01
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = '0005'
down_revision = '0004'
branch_labels = None
depends_on = None

SCHEMA = 'chatbot'
TOPICS = (
    "('jam_buka', 'wifi', 'pembayaran', 'reservasi', 'promo', 'fasilitas', 'kebijakan', "
    "'lokasi', 'lainnya')"
)


def upgrade() -> None:
    # Maksud lain di pesan yang sama, urut prioritas (mis. keluhan + pemesanan).
    op.add_column(
        'messages',
        sa.Column(
            'intent_secondary',
            postgresql.ARRAY(sa.Text()),
            nullable=False,
            server_default='{}',
        ),
        schema=SCHEMA,
    )
    # Hanya bila salah satu label pesan adalah info_resto.
    op.add_column('messages', sa.Column('intent_topic', sa.Text()), schema=SCHEMA)
    # Asisten menjawab "belum punya informasinya": info yang perlu diisi pemilik.
    op.add_column(
        'messages',
        sa.Column('intent_unanswered', sa.Boolean(), nullable=False, server_default=sa.false()),
        schema=SCHEMA,
    )
    op.create_check_constraint(
        'ck_messages_intent_topic',
        'messages',
        f'intent_topic IS NULL OR intent_topic IN {TOPICS}',
        schema=SCHEMA,
    )


def downgrade() -> None:
    op.drop_constraint('ck_messages_intent_topic', 'messages', schema=SCHEMA)
    op.drop_column('messages', 'intent_unanswered', schema=SCHEMA)
    op.drop_column('messages', 'intent_topic', schema=SCHEMA)
    op.drop_column('messages', 'intent_secondary', schema=SCHEMA)
