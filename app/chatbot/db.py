"""Penyimpanan sesi di Postgres, skema `chatbot` (kontrak-chatbot.md 5.5).

Layanan memakai role database sendiri yang hanya berhak atas skema `chatbot`
(lihat deploy/postgres-role.sql). Setiap query memakai tenant dari token.
Struktur tabel dibuat oleh migrasi Alembic di folder migrations/.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import timedelta
from functools import wraps

from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    Numeric,
    Table,
    Text,
    and_,
    delete,
    func,
    or_,
    select,
    update,
)
from sqlalchemy import text as sql_text
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID, insert
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from app.chatbot.auth import ChatAuthError, ChatClaims
from app.chatbot.intent import INTENT_VERSION, IntentResult
from app.chatbot.store import (
    STALE_TURN_SECONDS,
    IntentReview,
    SessionState,
    StoreError,
    TurnRecord,
    mask_personal_data,
)

SCHEMA = 'chatbot'
MAX_CONTENT = 4000  # sama dengan CHECK di migrasi 0001
metadata = MetaData(schema=SCHEMA)

sessions = Table(
    'sessions',
    metadata,
    Column('id', UUID(as_uuid=False), primary_key=True),
    Column('tenant_id', UUID(as_uuid=False), nullable=False),
    Column('table_id', UUID(as_uuid=False), nullable=False),
    Column('upsell_done', Boolean, nullable=False, server_default='false'),
    Column('complaints_reported', Integer, nullable=False, server_default='0'),
    Column('created_at', DateTime(timezone=True), nullable=False, server_default=func.now()),
)

messages = Table(
    'messages',
    metadata,
    Column('id', BigInteger, primary_key=True, autoincrement=True),
    Column(
        'session_id',
        UUID(as_uuid=False),
        ForeignKey(f'{SCHEMA}.sessions.id', ondelete='CASCADE'),
        nullable=False,
    ),
    Column('tenant_id', UUID(as_uuid=False), nullable=False),
    Column('client_message_id', UUID(as_uuid=False), nullable=False),
    Column('role', Text, nullable=False),
    Column('status', Text, nullable=False),
    Column('content', Text, nullable=False, server_default=''),
    Column('cards', JSONB, nullable=False, server_default='[]'),
    Column('tool_calls', JSONB, nullable=False, server_default='[]'),
    Column('events', JSONB),
    Column('tokens_in', Integer, nullable=False, server_default='0'),
    Column('tokens_out', Integer, nullable=False, server_default='0'),
    Column('cost_estimate', Numeric(12, 6), nullable=False, server_default='0'),
    Column('latency_ms', Integer),
    Column('first_text_ms', Integer),
    Column('quick_reply', Boolean, nullable=False, server_default='false'),
    Column('intent', Text),
    Column('intent_source', Text),
    Column('intent_version', Text),
    Column('intent_model_version', Text),
    Column('intent_confidence', Float),
    Column('intent_tokens_in', Integer, nullable=False, server_default='0'),
    Column('intent_tokens_out', Integer, nullable=False, server_default='0'),
    Column('intent_cost_estimate', Numeric(12, 6), nullable=False, server_default='0'),
    Column('intent_secondary', ARRAY(Text), nullable=False, server_default='{}'),
    Column('intent_topic', Text),
    Column('intent_unanswered', Boolean, nullable=False, server_default='false'),
    Column('created_at', DateTime(timezone=True), nullable=False, server_default=func.now()),
)

intent_review_queue = Table(
    'intent_review_queue',
    metadata,
    Column('id', BigInteger, primary_key=True, autoincrement=True),
    Column('tenant_id', UUID(as_uuid=False), nullable=False),
    Column('session_id', UUID(as_uuid=False), nullable=False),
    Column('client_message_id', UUID(as_uuid=False), nullable=False),
    Column('previous', Text, nullable=False, server_default=''),
    Column('message', Text, nullable=False),
    Column('intent', Text, nullable=False),
    Column('intent_source', Text, nullable=False),
    Column('model_version', Text),
    Column('model_intent', Text),
    Column('model_confidence', Float),
    Column('llm_intent', Text),
    Column('reason', Text, nullable=False),
    Column('created_at', DateTime(timezone=True), nullable=False, server_default=func.now()),
)


def _store_errors[**P, R](method: Callable[P, Awaitable[R]]) -> Callable[P, Awaitable[R]]:
    @wraps(method)
    async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return await method(*args, **kwargs)
        except SQLAlchemyError as error:
            raise StoreError(error.__class__.__name__) from error

    return wrapper


def async_database_url(url: str) -> str:
    """DSN Postgres biasa diubah ke driver asyncpg."""
    for prefix in ('postgresql://', 'postgres://'):
        if url.startswith(prefix):
            return 'postgresql+asyncpg://' + url[len(prefix) :]
    return url


def create_engine(url: str) -> AsyncEngine:
    return create_async_engine(
        async_database_url(url),
        pool_size=5,
        max_overflow=2,
        pool_pre_ping=True,
        pool_recycle=300,
        connect_args={
            'server_settings': {'application_name': 'tumbass-chatbot'},
            'statement_cache_size': 0,
            'prepared_statement_cache_size': 0,
        },
    )


def _owned(claims: ChatClaims):
    """Filter baris pesan milik sesi dan tenant dari token."""
    return and_(
        messages.c.session_id == claims.session_id, messages.c.tenant_id == claims.tenant_id
    )


class PostgresSessionStore:
    def __init__(self, engine: AsyncEngine):
        self.engine = engine

    @_store_errors
    async def load(self, claims: ChatClaims, history_turns: int) -> SessionState:
        async with self.engine.begin() as connection:
            await connection.execute(
                insert(sessions)
                .values(id=claims.session_id, tenant_id=claims.tenant_id, table_id=claims.table_id)
                .on_conflict_do_nothing(index_elements=['id'])
            )
            stored = (
                await connection.execute(
                    select(sessions.c.upsell_done, sessions.c.complaints_reported).where(
                        sessions.c.id == claims.session_id,
                        sessions.c.tenant_id == claims.tenant_id,
                        sessions.c.table_id == claims.table_id,
                    )
                )
            ).first()
            if stored is None:
                # Id sesi sudah dipakai tenant/meja lain: jangan pernah dibaca lintas tenant.
                raise ChatAuthError('TOKEN_INVALID', 'Sesi tidak valid.')
            count = await connection.scalar(
                select(func.count()).where(_owned(claims), messages.c.role == 'user')
            )
            rows = (
                await connection.execute(
                    select(messages.c.role, messages.c.content, messages.c.cards)
                    .where(_owned(claims), messages.c.status == 'completed')
                    .order_by(messages.c.created_at.desc(), messages.c.id.desc())
                    .limit(2 * history_turns)
                )
            ).all()
        return SessionState(
            claims.session_id,
            claims.tenant_id,
            claims.table_id,
            history=[
                {'role': row.role, 'content': row.content, 'cards': row.cards}
                for row in reversed(rows)
            ],
            upsell_done=stored.upsell_done,
            message_count=count or 0,
            complaints_reported=stored.complaints_reported,
        )

    @_store_errors
    async def replay(self, claims: ChatClaims, client_message_id: str) -> list[dict] | None:
        async with self.engine.connect() as connection:
            return await connection.scalar(
                select(messages.c.events).where(
                    _owned(claims),
                    messages.c.client_message_id == client_message_id,
                    messages.c.role == 'assistant',
                    messages.c.status == 'completed',
                )
            )

    @_store_errors
    async def begin_turn(
        self, claims: ChatClaims, client_message_id: str, text: str, *, quick_reply: bool = False
    ) -> bool:
        async with self.engine.begin() as connection:
            await connection.execute(
                update(messages)
                .where(
                    _owned(claims),
                    messages.c.role == 'user',
                    messages.c.status == 'pending',
                    messages.c.created_at < func.now() - timedelta(seconds=STALE_TURN_SECONDS),
                )
                .values(status='aborted')
            )
            statement = insert(messages).values(
                session_id=claims.session_id,
                tenant_id=claims.tenant_id,
                client_message_id=client_message_id,
                role='user',
                status='pending',
                content=mask_personal_data(text)[:MAX_CONTENT],
                quick_reply=quick_reply,
            )
            # Retry dengan clientMessageId yang sama setelah gagal/terputus boleh diulang.
            statement = statement.on_conflict_do_update(
                index_elements=['session_id', 'client_message_id'],
                # Harus literal, sama persis dengan predikat index parsial di migrasi 0001.
                # Sebagai parameter ($n), Postgres berhenti bisa mencocokkan index setelah
                # prepared statement beralih ke generic plan (eksekusi ke-6 di satu koneksi).
                index_where=sql_text("role = 'user'"),
                set_={
                    'status': 'pending',
                    'content': statement.excluded.content,
                    'quick_reply': statement.excluded.quick_reply,
                    'created_at': func.now(),
                },
                where=or_(messages.c.status == 'aborted', messages.c.status == 'failed'),
            ).returning(messages.c.id)
            try:
                async with connection.begin_nested():
                    inserted = await connection.scalar(statement)
            except IntegrityError:
                # Indeks unik `pending` per sesi: giliran lain masih berjalan.
                return False
            return inserted is not None

    @_store_errors
    async def finish_turn(self, claims: ChatClaims, record: TurnRecord) -> None:
        reply = record.reply
        usage = {
            'tokens_in': record.input_tokens,
            'tokens_out': record.output_tokens,
            'cost_estimate': record.cost_estimate,
            'latency_ms': record.latency_ms,
            'first_text_ms': record.first_text_ms,
            'tool_calls': record.tools,
        }
        async with self.engine.begin() as connection:
            result = await connection.execute(
                update(messages)
                .where(
                    _owned(claims),
                    messages.c.client_message_id == record.client_message_id,
                    messages.c.role == 'user',
                    messages.c.status == 'pending',
                )
                # Giliran gagal tetap mencatat token yang terpakai pada baris pesan pelanggan.
                .values(status=record.status, **({} if reply else usage))
            )
            if result.rowcount == 0 or reply is None:
                return
            await connection.execute(
                insert(messages).values(
                    session_id=claims.session_id,
                    tenant_id=claims.tenant_id,
                    client_message_id=record.client_message_id,
                    role='assistant',
                    status='completed',
                    content=mask_personal_data(reply['content'])[:MAX_CONTENT],
                    cards=reply['cards'],
                    events=record.events,
                    **usage,
                )
            )
            await connection.execute(
                update(sessions)
                .where(sessions.c.id == claims.session_id, sessions.c.tenant_id == claims.tenant_id)
                .values(
                    upsell_done=record.session.upsell_done,
                    complaints_reported=record.session.complaints_reported,
                )
            )

    @_store_errors
    async def history(self, claims: ChatClaims) -> list[dict]:
        async with self.engine.connect() as connection:
            rows = await connection.execute(
                select(messages.c.role, messages.c.content, messages.c.cards)
                .where(_owned(claims), messages.c.status == 'completed')
                .order_by(messages.c.created_at, messages.c.id)
            )
            return [{'role': row.role, 'content': row.content, 'cards': row.cards} for row in rows]

    @_store_errors
    async def purge(self, retention_days: int) -> int:
        limit = func.now() - timedelta(days=retention_days)
        async with self.engine.begin() as connection:
            result = await connection.execute(delete(sessions).where(sessions.c.created_at < limit))
            # Sesi yang dibuat dalam masa simpan tetap kehilangan pesan yang sudah lewat batas.
            await connection.execute(delete(messages).where(messages.c.created_at < limit))
            return result.rowcount

    @_store_errors
    async def set_intent(
        self,
        claims: ChatClaims,
        client_message_id: str,
        result: IntentResult,
        review: IntentReview | None = None,
    ) -> None:
        async with self.engine.begin() as connection:
            updated = await connection.execute(
                update(messages)
                .where(
                    _owned(claims),
                    messages.c.client_message_id == client_message_id,
                    messages.c.role == 'user',
                )
                .values(
                    intent=result.intent,
                    intent_source=result.source,
                    intent_version=INTENT_VERSION,
                    intent_model_version=result.model_version,
                    intent_confidence=result.confidence,
                    intent_tokens_in=result.tokens_in,
                    intent_tokens_out=result.tokens_out,
                    intent_cost_estimate=result.cost_usd,
                    intent_secondary=list(result.secondary),
                    intent_topic=result.topic,
                    intent_unanswered=result.unanswered,
                )
            )
            if updated.rowcount == 0 or review is None:
                return
            today = await connection.scalar(
                select(func.count()).where(
                    intent_review_queue.c.tenant_id == claims.tenant_id,
                    intent_review_queue.c.created_at >= func.now() - timedelta(days=1),
                )
            )
            if (today or 0) >= review.daily_limit:
                return
            await connection.execute(
                insert(intent_review_queue)
                .values(
                    tenant_id=claims.tenant_id,
                    session_id=claims.session_id,
                    client_message_id=client_message_id,
                    previous=mask_personal_data(review.previous)[:MAX_CONTENT],
                    message=mask_personal_data(review.message)[:MAX_CONTENT],
                    intent=result.intent,
                    intent_source=result.source,
                    model_version=result.model_version,
                    model_intent=result.model_intent,
                    model_confidence=result.model_confidence,
                    llm_intent=result.llm_intent,
                    reason=review.reason,
                )
                .on_conflict_do_nothing(index_elements=['session_id', 'client_message_id'])
            )

    @_store_errors
    async def purge_reviews(self, retention_days: int) -> int:
        limit = func.now() - timedelta(days=retention_days)
        async with self.engine.begin() as connection:
            result = await connection.execute(
                delete(intent_review_queue).where(intent_review_queue.c.created_at < limit)
            )
            return result.rowcount
