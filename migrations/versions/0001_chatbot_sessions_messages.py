"""Tabel sesi dan pesan chatbot (kontrak-chatbot.md 5.5).

Revision ID: 0001
Revises:
Create Date: 2026-11-16
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = '0001'
down_revision = None
branch_labels = None
depends_on = None

SCHEMA = 'chatbot'


def upgrade() -> None:
    op.create_table(
        'sessions',
        sa.Column('id', postgresql.UUID(), primary_key=True),
        sa.Column('tenant_id', postgresql.UUID(), nullable=False),
        sa.Column('table_id', postgresql.UUID(), nullable=False),
        sa.Column('upsell_done', sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column(
            'created_at', sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        schema=SCHEMA,
    )
    op.create_index('ix_sessions_created_at', 'sessions', ['created_at'], schema=SCHEMA)

    op.create_table(
        'messages',
        sa.Column('id', sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column(
            'session_id',
            postgresql.UUID(),
            sa.ForeignKey(f'{SCHEMA}.sessions.id', ondelete='CASCADE'),
            nullable=False,
        ),
        sa.Column('tenant_id', postgresql.UUID(), nullable=False),
        sa.Column('client_message_id', postgresql.UUID(), nullable=False),
        sa.Column('role', sa.Text(), nullable=False),
        sa.Column('status', sa.Text(), nullable=False),
        sa.Column('content', sa.Text(), nullable=False, server_default=''),
        sa.Column('cards', postgresql.JSONB(), nullable=False, server_default='[]'),
        sa.Column('tool_calls', postgresql.JSONB(), nullable=False, server_default='[]'),
        sa.Column('events', postgresql.JSONB()),
        sa.Column('tokens_in', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('tokens_out', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('cost_estimate', sa.Numeric(12, 6), nullable=False, server_default='0'),
        sa.Column('latency_ms', sa.Integer()),
        sa.Column(
            'created_at', sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint("role IN ('user', 'assistant')", name='ck_messages_role'),
        sa.CheckConstraint(
            "status IN ('pending', 'completed', 'aborted', 'failed')", name='ck_messages_status'
        ),
        sa.CheckConstraint('char_length(content) <= 4000', name='ck_messages_content_length'),
        schema=SCHEMA,
    )
    # Satu clientMessageId per sesi untuk pesan pelanggan (idempotensi retry).
    op.create_index(
        'ux_messages_client_message',
        'messages',
        ['session_id', 'client_message_id'],
        unique=True,
        schema=SCHEMA,
        postgresql_where=sa.text("role = 'user'"),
    )
    # Paling banyak satu giliran berjalan per sesi, juga lintas container.
    op.create_index(
        'ux_messages_one_pending_turn',
        'messages',
        ['session_id'],
        unique=True,
        schema=SCHEMA,
        postgresql_where=sa.text("role = 'user' AND status = 'pending'"),
    )
    op.create_index(
        'ix_messages_session_created', 'messages', ['session_id', 'created_at'], schema=SCHEMA
    )
    op.create_index('ix_messages_created_at', 'messages', ['created_at'], schema=SCHEMA)


def downgrade() -> None:
    op.drop_table('messages', schema=SCHEMA)
    op.drop_table('sessions', schema=SCHEMA)
