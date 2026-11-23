"""Kolom metrik untuk dasbor Asisten AI (kontrak-chatbot.md 5.5 dan 5.7).

Revision ID: 0002
Revises: 0001
Create Date: 2026-11-23
"""

import sqlalchemy as sa
from alembic import op

revision = '0002'
down_revision = '0001'
branch_labels = None
depends_on = None

SCHEMA = 'chatbot'


def upgrade() -> None:
    # Waktu sampai teks pertama dikirim; hanya diisi pada baris asisten.
    op.add_column('messages', sa.Column('first_text_ms', sa.Integer()), schema=SCHEMA)
    # Pesan pelanggan yang berasal dari tombol cepat.
    op.add_column(
        'messages',
        sa.Column('quick_reply', sa.Boolean(), nullable=False, server_default=sa.false()),
        schema=SCHEMA,
    )
    # Dasbor mengagregasi per tenant dalam rentang waktu.
    op.create_index(
        'ix_messages_tenant_created', 'messages', ['tenant_id', 'created_at'], schema=SCHEMA
    )


def downgrade() -> None:
    op.drop_index('ix_messages_tenant_created', table_name='messages', schema=SCHEMA)
    op.drop_column('messages', 'quick_reply', schema=SCHEMA)
    op.drop_column('messages', 'first_text_ms', schema=SCHEMA)
