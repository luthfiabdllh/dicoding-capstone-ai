"""Endpoint metrik dasbor (kontrak-chatbot.md 5.7). Agregat diuji ke Postgres bila
TEST_DATABASE_URL diisi; validasi dan token diuji tanpa database."""

import json
import os
import uuid
from datetime import datetime

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from app.chatbot.config import Settings
from app.chatbot.llm.fake import FakeLLM
from app.chatbot.metrics import MetricsRequest, collect_metrics
from app.main import create_app
from tests.conftest import PUBLIC_KEY, TABLE_ID, TENANT_ID

DATABASE_URL = os.environ.get('TEST_DATABASE_URL', '')
needs_postgres = pytest.mark.skipif(not DATABASE_URL, reason='TEST_DATABASE_URL tidak diisi')
OTHER_TENANT = 'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb'
SERVICE_TOKEN = 'service-token-' + 'x' * 32
SECRET_TEXT = 'nomor rahasia pelanggan'
BODY = {
    'from': '2026-11-22T17:00:00Z',  # 23 Nov 00.00 WIB
    'to': '2026-11-24T17:00:00Z',  # 25 Nov 00.00 WIB
    'tenants': [{'id': TENANT_ID, 'timezone': 'Asia/Jakarta'}],
}


class FakeContext:
    async def get_context(self, claims):
        raise AssertionError('tidak dipakai')


def make_client(store=None, token=SERVICE_TOKEN):
    settings = Settings(
        _env_file=None,
        chat_session_public_key=PUBLIC_KEY,
        llm_provider='fake',
        chatbot_service_token=token,
    )
    app = create_app(settings, llm=FakeLLM([]), context_provider=FakeContext(), store=store)
    return TestClient(app)


def post(client, body=BODY, token=SERVICE_TOKEN):
    return client.post('/v1/internal/metrics', headers={'X-Service-Token': token}, json=body)


def test_rejects_missing_or_wrong_service_token():
    with make_client() as client:
        assert post(client, token='salah').status_code == 401
        assert client.post('/v1/internal/metrics', json=BODY).status_code == 401
    with make_client(token='') as client:
        assert post(client, token='').status_code == 401


@pytest.mark.parametrize(
    'body',
    [
        {**BODY, 'to': '2026-12-30T00:00:00Z'},  # lebih dari 31 hari
        {**BODY, 'to': BODY['from']},
        {**BODY, 'from': '2026-11-22T17:00:00'},  # tanpa zona waktu
        {**BODY, 'tenants': [{'id': TENANT_ID, 'timezone': 'Mars/Olympus'}]},
        {**BODY, 'tenants': []},
        {
            **BODY,
            'combined': True,
            'tenants': [
                {'id': TENANT_ID, 'timezone': 'Asia/Jakarta'},
                {'id': OTHER_TENANT, 'timezone': 'UTC'},
            ],
        },
    ],
)
def test_rejects_invalid_ranges_and_tenants(body):
    with make_client() as client:
        assert post(client, body).status_code == 422


def test_needs_postgres_storage():
    with make_client() as client:
        response = post(client)
    assert response.status_code == 503
    assert response.json()['kode'] == 'METRICS_UNAVAILABLE'


@pytest.fixture
async def pg_engine():
    from app.chatbot.db import create_engine

    engine = create_engine(DATABASE_URL)
    async with engine.begin() as connection:
        await connection.execute(text('TRUNCATE chatbot.messages, chatbot.sessions'))
        sessions = [
            (str(uuid.uuid4()), TENANT_ID),
            (str(uuid.uuid4()), TENANT_ID),
            (str(uuid.uuid4()), OTHER_TENANT),
        ]
        for session_id, tenant in sessions:
            await connection.execute(
                text(
                    'INSERT INTO chatbot.sessions (id, tenant_id, table_id) '
                    'VALUES (:id, :tenant, :table)'
                ),
                {'id': session_id, 'tenant': tenant, 'table': TABLE_ID},
            )
        cart = [
            {'event': 'teks', 'data': {'delta': 'siap'}},
            {
                'event': 'keranjang_berubah',
                'data': {
                    'operasi': [
                        {'op': 'tambah', 'menuItemId': 'm1', 'quantity': 2},
                        {'op': 'tambah', 'menuItemId': 'm2', 'quantity': 1},
                        {'op': 'ubah', 'lineId': 'l1', 'quantity': 5},
                    ]
                },
            },
        ]
        rows = [
            # sesi, role, status, quick_reply, waktu UTC, token in/out, biaya,
            # teks pertama (ms), durasi (ms), events
            # 23 Nov 00.30 WIB: masih 22 Nov di UTC, harus masuk hari 23 jam 0.
            (0, 'user', 'completed', False, '2026-11-22T17:30:00Z', 0, 0, 0, None, None, None),
            (
                0,
                'assistant',
                'completed',
                False,
                '2026-11-22T17:30:03Z',
                900,
                40,
                0.002,
                1000,
                2500,
                cart,
            ),
            (0, 'user', 'completed', True, '2026-11-23T05:00:00Z', 0, 0, 0, None, None, None),
            (
                0,
                'assistant',
                'completed',
                False,
                '2026-11-23T05:00:02Z',
                800,
                20,
                0.001,
                3000,
                4000,
                None,
            ),
            # Giliran gagal: token tercatat di baris pelanggan.
            (1, 'user', 'failed', False, '2026-11-24T06:00:00Z', 500, 0, 0.0005, None, None, None),
            (1, 'user', 'aborted', False, '2026-11-24T06:05:00Z', 0, 0, 0, None, None, None),
            # Di luar rentang dan tenant lain tidak boleh terhitung.
            (1, 'user', 'completed', False, '2026-11-25T01:00:00Z', 0, 0, 0, None, None, None),
            (2, 'user', 'completed', False, '2026-11-23T05:00:00Z', 0, 0, 0, None, None, None),
            (2, 'assistant', 'completed', False, '2026-11-23T05:00:01Z', 999, 99, 9.0, 9, 9, cart),
        ]
        message_id = ''
        for row in rows:
            session, role, status, quick, at, t_in, t_out, cost, first, latency, events = row
            # Baris asisten berbagi client_message_id dengan pesan pelanggannya.
            if role == 'user':
                message_id = str(uuid.uuid4())
            await connection.execute(
                text(
                    'INSERT INTO chatbot.messages (session_id, tenant_id, client_message_id, role, '
                    'status, content, quick_reply, created_at, tokens_in, tokens_out, '
                    'cost_estimate, first_text_ms, latency_ms, events) VALUES (:session, :tenant, '
                    ':message, :role, :status, :content, :quick, :at, :t_in, :t_out, :cost, '
                    ':first, :latency, CAST(:events AS jsonb))'
                ),
                {
                    'session': sessions[session][0],
                    'tenant': sessions[session][1],
                    'message': message_id,
                    'role': role,
                    'status': status,
                    'content': SECRET_TEXT,
                    'quick': quick,
                    'at': datetime.fromisoformat(at),
                    't_in': t_in,
                    't_out': t_out,
                    'cost': cost,
                    'first': first,
                    'latency': latency,
                    'events': json.dumps(events) if events else None,
                },
            )
    yield engine
    await engine.dispose()


async def collect(engine, body=BODY):
    # Dipanggil langsung: engine terikat ke event loop tes, bukan loop TestClient.
    return json.loads(
        json.dumps(await collect_metrics(engine, MetricsRequest.model_validate(body)))
    )


@needs_postgres
async def test_aggregates_one_tenant_in_its_timezone(pg_engine):
    result = await collect(pg_engine)

    assert SECRET_TEXT not in json.dumps(result)
    [tenant] = result['tenants']
    assert tenant['tenantId'] == TENANT_ID
    assert tenant['totals'] == {
        'conversations': 2,
        'messages': 4,
        'quickReplyMessages': 1,
        'itemsAdded': 3,
        'failedTurns': 1,
        'abortedTurns': 1,
        'firstTextP50Ms': 2000,
        'firstTextP95Ms': 2900,
        'turnP95Ms': 3925,
        'tokensIn': 2200,
        'tokensOut': 60,
        'costUsd': pytest.approx(0.0035),
    }
    assert [day['date'] for day in tenant['daily']] == ['2026-11-23', '2026-11-24']
    assert tenant['daily'][0] == {
        'date': '2026-11-23',
        'conversations': 1,
        'messages': 2,
        'itemsAdded': 3,
        'costUsd': pytest.approx(0.003),
    }
    assert tenant['daily'][1]['messages'] == 2
    assert tenant['hourly'][0] == 1  # 00.30 WIB
    assert tenant['hourly'][12] == 1  # 05.00 UTC = 12.00 WIB
    assert tenant['hourly'][13] == 2  # 06.00 dan 06.05 UTC
    assert sum(tenant['hourly']) == 4


@needs_postgres
async def test_returns_each_requested_tenant_separately(pg_engine):
    body = {
        **BODY,
        'tenants': [
            {'id': TENANT_ID, 'timezone': 'Asia/Jakarta'},
            {'id': OTHER_TENANT, 'timezone': 'UTC'},
        ],
    }
    tenants = (await collect(pg_engine, body))['tenants']

    assert [t['tenantId'] for t in tenants] == [TENANT_ID, OTHER_TENANT]
    assert tenants[1]['totals']['messages'] == 1
    assert tenants[1]['totals']['costUsd'] == pytest.approx(9.0)
    assert tenants[1]['hourly'][5] == 1


@needs_postgres
async def test_combined_metrics_compute_percentiles_over_all_rows(pg_engine):
    body = {
        **BODY,
        'combined': True,
        'tenants': [
            {'id': TENANT_ID, 'timezone': 'UTC'},
            {'id': OTHER_TENANT, 'timezone': 'UTC'},
        ],
    }
    result = await collect(pg_engine, body)

    combined = result['combined']
    assert combined['totals']['messages'] == 5
    assert combined['totals']['conversations'] == 3
    assert combined['totals']['itemsAdded'] == 6
    assert combined['totals']['costUsd'] == pytest.approx(9.0035)
    # Teks pertama semua baris asisten: 9, 1000, 3000 ms.
    assert combined['totals']['firstTextP50Ms'] == 1000
    assert combined['totals']['firstTextP95Ms'] == 2800
    assert sum(combined['hourly']) == 5
    assert sum(day['conversations'] for day in combined['daily']) >= 3


@needs_postgres
async def test_combined_is_null_unless_requested(pg_engine):
    assert (await collect(pg_engine))['combined'] is None
