"""Label intent pesan pelanggan dan antrean contoh untuk validasi (rencana-intent.md Fase A).

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-01
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = '0003'
down_revision = '0002'
branch_labels = None
depends_on = None

SCHEMA = 'chatbot'
LABELS = "('pemesanan', 'tanya_menu', 'info_resto', 'keluhan', 'sapaan_penutup', 'di_luar_topik')"


def upgrade() -> None:
    # Hanya diisi pada baris pelanggan, setelah giliran selesai (tugas latar belakang).
    columns = [
        sa.Column('intent', sa.Text()),
        # aturan (dari tool agen) | model | llm
        sa.Column('intent_source', sa.Text()),
        sa.Column('intent_version', sa.Text()),
        sa.Column('intent_model_version', sa.Text()),
        sa.Column('intent_confidence', sa.Float()),
        # Biaya pelabelan dicatat terpisah dari biaya chat.
        sa.Column('intent_tokens_in', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('intent_tokens_out', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('intent_cost_estimate', sa.Numeric(12, 6), nullable=False, server_default='0'),
    ]
    for column in columns:
        op.add_column('messages', column, schema=SCHEMA)
    op.create_check_constraint(
        'ck_messages_intent', 'messages', f'intent IS NULL OR intent IN {LABELS}', schema=SCHEMA
    )
    op.create_check_constraint(
        'ck_messages_intent_source',
        'messages',
        "intent_source IS NULL OR intent_source IN ('aturan', 'model', 'llm')",
        schema=SCHEMA,
    )
    # Agregat dasbor per tenant, tanggal, dan label.
    op.create_index(
        'ix_messages_tenant_created_intent',
        'messages',
        ['tenant_id', 'created_at', 'intent'],
        schema=SCHEMA,
        postgresql_where=sa.text("role = 'user'"),
    )

    # Contoh untuk pelabel tim DS (Fase V): hanya tim pengembang, masa simpan 90 hari.
    # Tidak dihapus bersama sesi agar bisa disimpan lebih lama dari riwayat chat.
    op.create_table(
        'intent_review_queue',
        sa.Column('id', sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column('tenant_id', postgresql.UUID(), nullable=False),
        sa.Column('session_id', postgresql.UUID(), nullable=False),
        sa.Column('client_message_id', postgresql.UUID(), nullable=False),
        # Disamarkan seperti chatbot.messages.
        sa.Column('previous', sa.Text(), nullable=False, server_default=''),
        sa.Column('message', sa.Text(), nullable=False),
        sa.Column('intent', sa.Text(), nullable=False),
        sa.Column('intent_source', sa.Text(), nullable=False),
        sa.Column('model_version', sa.Text()),
        sa.Column('model_intent', sa.Text()),
        sa.Column('model_confidence', sa.Float()),
        sa.Column('llm_intent', sa.Text()),
        # sulit (LLM atau keyakinan rendah) | acak
        sa.Column('reason', sa.Text(), nullable=False),
        sa.Column(
            'created_at', sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint("reason IN ('sulit', 'acak')", name='ck_intent_review_reason'),
        sa.CheckConstraint('char_length(message) <= 4000', name='ck_intent_review_message'),
        sa.CheckConstraint('char_length(previous) <= 4000', name='ck_intent_review_previous'),
        sa.UniqueConstraint('session_id', 'client_message_id', name='ux_intent_review_message'),
        schema=SCHEMA,
    )
    op.create_index(
        'ix_intent_review_tenant_created',
        'intent_review_queue',
        ['tenant_id', 'created_at'],
        schema=SCHEMA,
    )


def downgrade() -> None:
    op.drop_table('intent_review_queue', schema=SCHEMA)
    op.drop_index('ix_messages_tenant_created_intent', table_name='messages', schema=SCHEMA)
    op.drop_constraint('ck_messages_intent_source', 'messages', schema=SCHEMA)
    op.drop_constraint('ck_messages_intent', 'messages', schema=SCHEMA)
    for name in (
        'intent_cost_estimate',
        'intent_tokens_out',
        'intent_tokens_in',
        'intent_confidence',
        'intent_model_version',
        'intent_version',
        'intent',
        'intent_source',
    ):
        op.drop_column('messages', name, schema=SCHEMA)
