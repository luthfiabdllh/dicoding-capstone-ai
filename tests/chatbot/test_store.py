"""Perilaku penyimpanan sesi. Tes umum dijalankan untuk memori dan Postgres;
Postgres hanya bila TEST_DATABASE_URL diisi (role dan migrasi sudah dijalankan)."""

import asyncio
import os
import uuid

import pytest
from sqlalchemy import select, text, update

from app.chatbot.auth import ChatAuthError, ChatClaims
from app.chatbot.store import InMemorySessionStore, SessionState, TurnRecord
from tests.conftest import TABLE_ID, TENANT_ID

DATABASE_URL = os.environ.get('TEST_DATABASE_URL', '')
needs_postgres = pytest.mark.skipif(not DATABASE_URL, reason='TEST_DATABASE_URL tidak diisi')


def claims(session_id: str | None = None, tenant_id: str = TENANT_ID) -> ChatClaims:
    return ChatClaims(session_id or str(uuid.uuid4()), tenant_id, TABLE_ID, 'token')


def completed(message_id: str, session: SessionState, reply: str, cards=None) -> TurnRecord:
    session.remember('pesan', reply, cards or [])
    events = [{'event': 'teks', 'data': {'delta': reply}}, {'event': 'selesai', 'data': {}}]
    return TurnRecord(message_id, 'completed', events, session, input_tokens=10, output_tokens=5)


async def clean_engine():
    from app.chatbot.db import create_engine

    engine = create_engine(DATABASE_URL)
    async with engine.begin() as connection:
        await connection.execute(text('TRUNCATE chatbot.messages, chatbot.sessions'))
    return engine


@pytest.fixture
async def engine():
    engine = await clean_engine()
    yield engine
    await engine.dispose()


@pytest.fixture(params=['memori', pytest.param('postgres', marks=needs_postgres)])
async def store(request):
    if request.param == 'memori':
        yield InMemorySessionStore()
        return
    from app.chatbot.db import PostgresSessionStore

    engine = await clean_engine()
    yield PostgresSessionStore(engine)
    await engine.dispose()


async def test_completed_turns_build_history_and_can_be_replayed(store):
    me = claims()
    card = {'judul': 'Favorit', 'menuItemIds': ['m1']}
    for number in range(3):
        message_id = str(uuid.uuid4())
        session = await store.load(me, history_turns=10)
        assert await store.begin_turn(me, message_id, f'pesan {number}')
        session.upsell_done = number == 2
        session.complaints_reported = number
        record = completed(message_id, session, f'balasan {number}', [card] if number else [])
        await store.finish_turn(me, record)

    session = await store.load(me, history_turns=2)
    history = await store.history(me)

    assert session.message_count == 3 and session.upsell_done
    assert session.complaints_reported == 2
    assert [entry['content'] for entry in session.history] == [
        'pesan 1',
        'balasan 1',
        'pesan 2',
        'balasan 2',
    ]
    assert len(history) == 6 and history[-1]['cards'] == [card]
    assert await store.replay(me, message_id) == record.events


async def test_only_one_turn_runs_per_session_even_concurrently(store):
    me = claims()
    await store.load(me, history_turns=10)
    first, second = str(uuid.uuid4()), str(uuid.uuid4())

    results = await asyncio.gather(
        store.begin_turn(me, first, 'a'), store.begin_turn(me, second, 'b')
    )

    assert sorted(results) == [False, True]
    winner = first if results[0] else second
    session = await store.load(me, history_turns=10)
    await store.finish_turn(me, completed(winner, session, 'ok'))
    assert await store.begin_turn(me, str(uuid.uuid4()), 'c')


async def test_failed_or_aborted_turns_can_be_retried_but_completed_ones_cannot(store):
    me = claims()
    session = await store.load(me, history_turns=10)
    message_id = str(uuid.uuid4())

    assert await store.begin_turn(me, message_id, 'soto')
    await store.finish_turn(me, TurnRecord(message_id, 'failed', [], session))
    assert await store.replay(me, message_id) is None
    assert await store.begin_turn(me, message_id, 'soto')
    await store.finish_turn(me, completed(message_id, session, 'siap'))

    assert not await store.begin_turn(me, message_id, 'soto')
    assert [entry['content'] for entry in await store.history(me)] == ['soto', 'siap']


async def test_sessions_are_scoped_to_the_tenant_in_the_token(store):
    session_id = str(uuid.uuid4())
    mine = claims(session_id)
    session = await store.load(mine, history_turns=10)
    message_id = str(uuid.uuid4())
    await store.begin_turn(mine, message_id, 'halo')
    await store.finish_turn(mine, completed(message_id, session, 'hai'))
    other = claims(session_id, tenant_id='bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb')

    assert await store.history(other) == []
    assert await store.replay(other, message_id) is None


@needs_postgres
async def test_postgres_rejects_a_session_id_reused_by_another_tenant(engine):
    from app.chatbot.db import PostgresSessionStore

    store = PostgresSessionStore(engine)
    session_id = str(uuid.uuid4())
    await store.load(claims(session_id), history_turns=10)

    with pytest.raises(ChatAuthError):
        await store.load(
            claims(session_id, tenant_id='bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb'), history_turns=10
        )


@needs_postgres
async def test_postgres_stale_turns_purge_masking_and_failed_usage(engine):
    from app.chatbot.db import PostgresSessionStore, messages, sessions

    store = PostgresSessionStore(engine)
    me = claims()
    session = await store.load(me, history_turns=10)
    stuck, failed = str(uuid.uuid4()), str(uuid.uuid4())
    assert await store.begin_turn(me, stuck, 'telepon saya 0812 3456 7890')
    async with engine.begin() as connection:
        await connection.execute(
            update(messages).values(created_at=text("now() - interval '10 minutes'"))
        )

    # Giliran yang macet (container mati) tidak mengunci sesi selamanya.
    assert await store.begin_turn(me, failed, 'soto')
    await store.finish_turn(
        me, TurnRecord(failed, 'failed', [], session, input_tokens=120, output_tokens=7)
    )
    async with engine.connect() as connection:
        rows = (
            await connection.execute(
                select(messages.c.content, messages.c.status, messages.c.tokens_in).order_by(
                    messages.c.id
                )
            )
        ).all()
    assert rows[0].status == 'aborted' and '3456' not in rows[0].content
    assert (rows[1].status, rows[1].tokens_in) == ('failed', 120)

    async with engine.begin() as connection:
        await connection.execute(
            update(sessions).values(created_at=text("now() - interval '31 days'"))
        )
    assert await store.purge(30) == 1
    assert await store.history(me) == []


@needs_postgres
async def test_postgres_keeps_accepting_turns_after_statements_are_cached(engine):
    # Regresi: ON CONFLICT dengan predikat ber-parameter gagal mulai eksekusi ke-6
    # di satu koneksi, saat Postgres beralih ke generic plan.
    from app.chatbot.db import PostgresSessionStore

    store = PostgresSessionStore(engine)
    session_claims = claims()
    for _ in range(8):
        message_id = str(uuid.uuid4())
        session = await store.load(session_claims, 10)
        assert await store.begin_turn(session_claims, message_id, 'pesan')
        await store.finish_turn(session_claims, completed(message_id, session, 'balasan'))

    assert len(await store.history(session_claims)) == 16
