import json
import logging
import uuid

import pytest
from fastapi.testclient import TestClient

from app.chatbot.auth import ChatAuthError, verify_chat_token
from app.chatbot.config import Settings
from app.chatbot.llm.fake import FakeLLM, Step
from app.chatbot.nest_client import UpstreamError
from app.main import create_app
from tests.conftest import PUBLIC_KEY, load_context, mint_token


class FakeContext:
    def __init__(self, error: Exception | None = None):
        self.error = error
        self.calls = 0

    async def get_context(self, claims):
        self.calls += 1
        if self.error:
            raise self.error
        return load_context()


def make_client(steps=None, context=None, **settings_overrides):
    settings = Settings(
        _env_file=None,
        chat_session_public_key=PUBLIC_KEY,
        llm_provider='fake',
        # Pelabelan intent memanggil LLM yang sama; diuji terpisah di test_intent_service.py.
        **{'intent_enabled': False, **settings_overrides},
    )
    llm = FakeLLM(steps or [])
    context = context or FakeContext()
    client = TestClient(create_app(settings, llm=llm, context_provider=context))
    return client, llm, context


def send(client, token, message='halo', client_message_id=None, cart=None):
    return client.post(
        '/v1/chat/messages',
        headers={'Authorization': f'Bearer {token}'},
        json={
            'message': message,
            'cart': cart or [],
            'clientMessageId': client_message_id or str(uuid.uuid4()),
        },
    )


def parse_sse(body: str) -> list[dict]:
    events = []
    for block in body.strip().split('\n\n'):
        lines = dict(line.split(': ', 1) for line in block.splitlines() if ': ' in line)
        if 'event' in lines:
            events.append({'event': lines['event'], 'data': json.loads(lines['data'])})
    return events


def test_streams_events_as_sse():
    client, _, _ = make_client([Step(text='Halo, mau pesan apa?')])
    with client:
        response = send(client, mint_token())

    assert response.status_code == 200
    assert response.headers['content-type'].startswith('text/event-stream')
    assert response.headers['x-accel-buffering'] == 'no'
    events = parse_sse(response.text)
    assert events[0]['event'] == 'teks' and events[-1]['event'] == 'selesai'


@pytest.mark.parametrize(
    ('headers', 'code'),
    [
        ({}, 'TOKEN_INVALID'),
        ({'Authorization': f'Bearer {mint_token(expires_in=-120)}'}, 'TOKEN_EXPIRED'),
        ({'Authorization': 'Bearer palsu'}, 'TOKEN_INVALID'),
    ],
)
def test_rejects_missing_invalid_and_expired_tokens(headers, code):
    client, llm, _ = make_client()
    with client:
        response = client.post(
            '/v1/chat/messages',
            headers=headers,
            json={'message': 'halo', 'clientMessageId': str(uuid.uuid4())},
        )

    assert response.status_code == 401
    assert response.json()['kode'] == code
    assert llm.calls == []


def test_rejects_long_messages_and_bad_bodies():
    client, _, _ = make_client()
    with client:
        too_long = send(client, mint_token(), message='a' * 501)
        bad = client.post(
            '/v1/chat/messages',
            headers={'Authorization': f'Bearer {mint_token()}'},
            json={'message': 'halo'},
        )

    assert too_long.status_code == 422 and too_long.json()['kode'] == 'MESSAGE_TOO_LONG'
    assert bad.status_code == 422 and bad.json()['kode'] == 'INVALID_REQUEST'


def test_replays_a_retried_message_without_calling_the_model_again():
    client, llm, _ = make_client([Step(text='Siap.')])
    token = mint_token(session_id='5e550000-0000-4000-8000-000000000001')
    message_id = str(uuid.uuid4())
    with client:
        first = send(client, token, client_message_id=message_id)
        retry = send(client, token, client_message_id=message_id)

    assert len(llm.calls) == 1
    assert parse_sse(first.text) == parse_sse(retry.text)


def test_one_active_turn_per_session():
    client, _, _ = make_client()
    token = mint_token(session_id='5e550000-0000-4000-8000-000000000002')
    with client:
        claims = verify_chat_token(token, PUBLIC_KEY)
        # Giliran lain (mis. dari container lain) sedang berjalan untuk sesi ini.
        client.portal.call(client.app.state.store.begin_turn, claims, str(uuid.uuid4()), 'halo')
        response = send(client, token)

    assert response.status_code == 409
    assert response.json()['kode'] == 'TURN_IN_PROGRESS'


def test_limits_messages_per_session():
    client, _, _ = make_client(max_messages_per_session=2)
    token = mint_token(session_id='5e550000-0000-4000-8000-000000000003')
    with client:
        statuses = [send(client, token).status_code for _ in range(3)]

    assert statuses == [200, 200, 429]


def test_does_not_limit_by_ip_behind_the_nest_proxy():
    # Di belakang proxy Nest semua pelanggan berbagi satu IP; batas per IP ada di Nest.
    client, _, _ = make_client(max_messages_per_session=1)
    with client:
        statuses = [
            send(client, mint_token(session_id=str(uuid.uuid4()))).status_code for _ in range(25)
        ]

    assert statuses == [200] * 25


def test_maps_upstream_and_revoked_sessions():
    upstream, _, _ = make_client(context=FakeContext(UpstreamError('down')))
    revoked, _, _ = make_client(
        context=FakeContext(ChatAuthError('TOKEN_INVALID', 'Sesi chat tidak berlaku lagi.'))
    )
    with upstream, revoked:
        down = send(upstream, mint_token())
        gone = send(revoked, mint_token())

    assert down.status_code == 503 and down.json()['kode'] == 'UPSTREAM_UNAVAILABLE'
    assert gone.status_code == 401 and gone.json()['kode'] == 'TOKEN_INVALID'


def test_global_switch_disables_the_chatbot():
    client, llm, context = make_client(chatbot_enabled=False)
    with client:
        response = send(client, mint_token())

    assert response.status_code == 403 and response.json()['kode'] == 'CHATBOT_DISABLED'
    assert context.calls == 0 and llm.calls == []


def test_history_is_scoped_to_the_token_session():
    client, _, _ = make_client([Step(text='Halo!')])
    mine = mint_token(session_id='5e550000-0000-4000-8000-000000000004')
    other_tenant = mint_token(
        session_id='5e550000-0000-4000-8000-000000000004',
        tenant_id='bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb',
    )
    with client:
        send(client, mine, message='halo')
        own = client.get('/v1/chat/history', headers={'Authorization': f'Bearer {mine}'})
        foreign = client.get(
            '/v1/chat/history', headers={'Authorization': f'Bearer {other_tenant}'}
        )

    assert [m['peran'] for m in own.json()['pesan']] == ['pengguna', 'asisten']
    # Session id sama tetapi tenant berbeda tidak boleh membaca riwayat yang sama.
    assert foreign.json()['pesan'] == []


def test_cors_allows_tenant_hostnames_from_the_regex():
    client, _, _ = make_client(
        cors_origins=['http://www.tumbass.localhost:5173'],
        cors_origin_regex=r'^http://[a-z0-9-]+\.tumbass\.localhost:5173$',
    )

    def preflight(origin):
        return client.options(
            '/v1/chat/messages',
            headers={
                'Origin': origin,
                'Access-Control-Request-Method': 'POST',
                'Access-Control-Request-Headers': 'authorization,content-type',
            },
        )

    tenant = preflight('http://banyubening.tumbass.localhost:5173')
    assert tenant.status_code == 200
    assert tenant.headers['access-control-allow-origin'] == (
        'http://banyubening.tumbass.localhost:5173'
    )
    assert preflight('http://evil.example.com').status_code == 400


def test_turn_log_records_quick_reply_usage_without_message_text():
    records: list[dict] = []

    class Capture(logging.Handler):
        def emit(self, record):
            if record.getMessage().startswith('{'):
                records.append(json.loads(record.getMessage()))

    handler = Capture()
    logging.getLogger('chatbot').addHandler(handler)
    try:
        client, _, _ = make_client([Step(text='Siap.'), Step(text='Siap.')])
        with client:
            send(client, mint_token(), message='rahasia pelanggan')
            client.post(
                '/v1/chat/messages',
                headers={'Authorization': f'Bearer {mint_token()}'},
                json={
                    'message': 'Pedas',
                    'quickReplyId': 'q1',
                    'clientMessageId': str(uuid.uuid4()),
                },
            )
    finally:
        logging.getLogger('chatbot').removeHandler(handler)

    turns = [record for record in records if record['msg'] == 'chat_turn']
    assert [turn['quick_reply'] for turn in turns] == [False, True]
    assert 'rahasia' not in json.dumps(turns)
